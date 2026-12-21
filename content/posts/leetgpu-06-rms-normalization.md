---
title: "LeetGPU CUDA 练习（6）：RMSNorm，一次通过，复查时才发现两处越界"
date: 2026-12-01T16:07:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507355309/"
  note: "原文只有两张成绩截图。本文补充了设计、本地评测的数据和事后复查的结果。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "RMSNorm"]
summary: "把 Softmax 的经验直接用上，第一版就通过了：两个 kernel，float4 读写、warp shuffle、最后一个块收尾，本地 17 µs，LeetGPU 0.04 ms、91.2 百分位。复查时发现一个全局数组少开了一格、一处读取在判断边界之前，测试都没有暴露。"
---

{{< series-nav >}}

第六题是 RMS Normalization。有了上一篇 Softmax 的经验，这题的第一版就用上了 `float4`、warp shuffle、“最后一个块收尾”和 `cuda::atomic_ref`，一次就通过了。所以这篇不长，重点放在复查时发现的两处越界：测试都通过了，代码却不完全对。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/rms-normalization>。

## 题目和上限

签名是 `extern "C" void solve(const float* input, float gamma, float beta, float* output, int N, float eps)`，gamma 和 beta 都是标量：

$$
\text{rms} = \sqrt{\frac{1}{N}\sum_i x_i^2 + \epsilon}, \qquad y_i = \gamma \cdot \frac{x_i}{\text{rms}} + \beta
$$

每个元素按 `torch.allclose`（1e-5）判定。性能测试 N = 100,000，输入在 (−10, 10) 均匀分布，γ = 1.5，β = 0，eps = 1e-5。

读 400 KB、写 400 KB，按带宽不到 1 µs，所以和 SwiGLU、Softmax 一样，瓶颈在发射和同步上。和真实模型不同的是，这道题对整个一维数组求一个 rms，需要一次跨块规约。

| 版本 | 做法 | 寄存器 | 本地 L2 热 / 冷 | kernel 本身 | LeetGPU | 百分位 |
|---|---|---|---|---|---|---|
| v0 | 2 个 kernel，各 98 个块：先求 rms，再归一化 | 26 / 28 | 0.0174 / 0.0184 ms | 6.6 + 4.3 µs | 0.04 ms | 91.2 |

## v0：两个 kernel

第一个 kernel 求 rms：每个线程用 `float4` 读 4 个数、算平方和，warp 内用 shuffle 规约，块内再规约一次，块的部分和写进全局数组；然后用 `atomic_ref` 的 `fetch_add`（acq_rel 语义）取号，最后到达的块把 98 个部分和加起来，算出 rms，顺便把计数器清零留给下一次调用：

```cpp
if (warp_id == 0) {
    my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sums[lane_id] : 0.0f);
    my_sum = warp_reduce_sum(my_sum);
    if (lane_id == 0) {
        g_partial_sums[blockIdx.x] = my_sum;
        is_last_block = (device_atomic(g_done_blocks).fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1);
    }
}
__syncthreads();
if (is_last_block) {
    my_sum = (threadIdx.x < gridDim.x ? g_partial_sums[threadIdx.x] : 0.0f);
    // ……块内规约 98 个部分和，lane 0 写 g_rms = sqrtf(my_sum / N + eps)，并把 g_done_blocks 清零
}
```

第二个 kernel 用 `float4` 读、算、写；N 不是 4 的倍数时，最后一组按剩下的个数逐个写。

本地 L2 热 0.0174 ms，两个 kernel 本身共 10.9 µs，`solve()` 一共 17.4 µs，其中约 6.5 µs 是两次发射和中间的空档。98 个块只填满了 GPU 的 11%，但在 10 万个元素的规模上，瓶颈是延迟而不是并行度，块再多也没用。

LeetGPU 上是 0.04 ms、91.2 百分位，而本地只有 0.017 ms。在这么小的规模上，LeetGPU 的计时里大概还有二十微秒左右的固定开销（SwiGLU 那题 600 KB，最好也只到 0.03 ms），所以比较不同写法时，以本地计时为准。

## 复查时发现的两处越界

这两处功能测试和性能测试都没有暴露。

**全局数组少开了一格。** 存每块部分和的 `g_partial_sums`，大小最初写成了 `(MAX_N + 3) / 4 / 256`，算出来是 97，向下取整了；可是 N = 100,000 时有 98 个块，`g_partial_sums[97]` 越界写。从 ELF 的符号表看，紧挨着它的是 libcu++ 的一个 1 字节空标记对象，所以碰巧没出事；如果编译器把计数器 `g_done_blocks` 排在后面，计数器就会被改掉，下一次调用就乱了。compute-sanitizer 只按整块内存分配查越界，不按单个 `__device__` 变量查，所以它也查不出来。当天改成了向上取整，仓库里是改过的版本：

```cpp
__device__ float g_partial_sums[((MAX_N + 3) / 4 + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK];
```

**先读后判断。** 两个 kernel 都是先读一个 `float4`，再判断下标是否超出 N：

```cpp
float4 value4 = ((float4*)input)[idx];  // may access unwanted mem area!
auto value = (4 * idx < N ? value4.x : 0.0f);
```

最后一个块里下标超出范围的线程，也会读一个 `float4`，memcheck 报了 28 次越界读。结果没错，因为读到的值都被三元表达式丢掉了；我在输入后面放的 NaN 保护区也就没有触发。保护区只能抓到“读到的值被用上了”的那种越界，抓不到读了又丢掉的。正确的写法是先判断 `4 * idx + 3 < N` 再按 `float4` 读，最后不足 4 个的元素逐个读。这一处还没改。

## RMSNorm 和 LayerNorm

主流大模型（LLaMA、Qwen、DeepSeek、Mistral、Gemma 等）基本都用 RMSNorm。和 LayerNorm 比，它只需要一次规约，不用减均值，所以没有大数相减的精度问题，也少一组 β 参数。不过在访存瓶颈下，两者的 kernel 速度其实差不多，真正的收益来自和残差加法、量化融合在一起。

真实模型里，RMSNorm 是一个 token 一行、一个块处理一行，γ 是一个向量，不需要跨块同步；这道题对整个数组求一个 rms，反而更难一些。LayerNorm 常说的 Welford 算法是为了数值稳定，不是为了速度；如果一行能整个放进寄存器，两遍扫描更简单，也更精确。

## 小结

1. **小规模的题，瓶颈在发射和同步。** kernel 之外的开销有 6.5 µs，比第二个 kernel 本身（4.3 µs）还长。
2. **测试通过不等于没有越界。** 越界写碰巧落在一个没人用的字节上，越界读的值又被丢掉了；compute-sanitizer 不查单个 `__device__` 变量的边界，NaN 保护区只抓用上了的值。
3. **全局数组的大小要向上取整。** 块数是向上取整算的，存每块结果的数组也必须一样。

还没做的：试一个 kernel 做完，比如一个 1024 线程的块读完全部 10 万个元素，省掉跨块同步，或者用协作发射加 `grid.sync()`，和现在的 17.4 µs 比一比；以及 LayerNorm 的两种写法，Welford 和整行放在寄存器里的两遍扫描。

下一篇是矩阵转置，第一道二维的题。
