---
title: "LeetGPU CUDA 练习（5）：Softmax，4 MB 的数据，时间全花在同步上"
date: 2026-11-30T23:07:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507297238/"
  note: "本文补充了本地评测的数据和事后的分析，并更正了原文的两处笔误（题目链接和 v0 下面贴的代码）。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "softmax"]
summary: "对整个数组做 softmax，按带宽两三微秒就能搬完，最好的版本也要三十多微秒：时间花在两次跨块规约的同步上。用全局标志自旋等待代替 kernel 边界反而更慢，还踩了三个坑；最后用 online softmax 把求最大值和求和合成一遍，做到 0.04 ms、95.3 百分位。"
---

{{< series-nav >}}

第五题是 Softmax：对整个数组做一次 softmax。它要先求全局最大值，再求指数和，最后逐个相除，中间有两次跨块的规约，每一次都要等所有块算完。这题的数据量和第二题 SwiGLU 一样小，瓶颈也一样不在带宽，而在同步上。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/softmax>。

## 题目和上限

签名是 `extern "C" void solve(const float* input, float* output, int N)`，参考实现是

$$
\text{output}[i] = \frac{e^{x_i - \max_j x_j}}{\sum_k e^{x_k - \max_j x_j}}
$$

每个元素按 `torch.allclose`（atol = rtol = 1e-5）判定。性能测试 N = 500,000，数值在 (−10, 10) 均匀分布。

读 2 MB、写 2 MB，按峰值带宽两三微秒就能搬完；而下面最好的版本，kernel 本身也要 30 多微秒。时间花在 kernel 发射、跨块的全局同步、每个块的内存栅栏和原子取号上。

本地评测在输入后面填的是 1e30 而不是 NaN 作越界保护：`fmaxf` 遇到 NaN 会返回另一个数，越界读到 NaN 反而会被悄悄忽略。

| 版本 | 做法 | 本地 L2 热 / 冷 | kernel 本身 | LeetGPU | 百分位 |
|---|---|---|---|---|---|
| v0_base | 3 个 kernel：求 max、求指数和、相除；每个 kernel 1,954 个块，跨块规约用“最后一个块收尾” | 0.0492 / 0.0522 ms | 14.5 + 15.0 + 6.9 µs | 0.05 ms | 85.4 |
| v1_fused | 合成 1 个 kernel（3 × 1,954 个块），后两个阶段的块自旋等待全局标志 | 0.0522 / 0.0548 ms | 40.7 µs | | |
| v2_online_softmax | 1 个 kernel（2 × 1,954 个块）：前一半用 online softmax 同时求出 (max, sum)，后一半等待之后做归一化 | 0.0333 / 0.0461 ms | 31.5 µs | 0.04 ms | 95.3 |
| v3_reduce_max_sync | v2 的 warp 内求 max 改用 `__reduce_max_sync` | 0.0358–0.0369 / 0.039–0.053 ms | 34.5–35.2 µs（同一轮 v2 为 35.5–36.0） | 0.06 ms | 82.3 |
| 实验 | v3 再换成 `__expf` / `__fdividef`：变慢 | 0.038 ms / | 37.3–38.9 µs | | |

L2 冷的耗时在 0.039 和 0.053 ms 两档之间跳，同一份代码也是这样，所以比较版本时以 kernel 本身的时间为准。LeetGPU 上每个版本只提交了一次，v2 和 v3 分别为 0.04 ms 和 0.06 ms。单次提交无法反映计时的波动范围。

## v0：三个 kernel

最直接的写法：求 max、求指数和、相除各一个 kernel。前两个 kernel 都要跨块规约，用的是上一篇点积里的“最后一个块收尾”：每个块把部分结果写进显存，原子取号，最后到达的块把所有部分结果规约起来。块内的规约用 warp shuffle。

本地 L2 热 0.0492 ms，三个 kernel 分别是 14.5、15.0、6.9 µs；LeetGPU 0.05 ms，85.4 百分位。

## v1：用自旋等待代替 kernel 边界

kernel 之间的间隔加起来有十几微秒，自然想到把三个 kernel 合成一个：发射 3 × 1,954 个块，第一组求 max，第二组等 max 算完再求指数和，第三组等两者都算完再相除。“等”的办法是让块的 0 号线程轮询一个全局标志：

```cpp
if (threadIdx.x == 0) {
    while (*(volatile unsigned int*)&g_done_max_blocks != (unsigned int)-1) {
        __nanosleep(100);
    }
}
__syncthreads();
```

结果反而慢了：kernel 本身 40.7 µs，比三个 kernel 加起来的 36.4 µs 还多。kernel 边界本身就是硬件实现的全局屏障，代价只有几微秒；而自旋等待的块一直占着 SM 上的位置，干活的块反而少了。另外，这种写法依赖块大致按编号顺序被调度，否则等待的块可能把位置占满，干活的块上不来；CUDA 并不保证这个顺序，只有协作发射（cooperative launch）才保证所有块同时驻留。

写对它也不容易，下面三个坑都是实测踩到的：

- **编译器把轮询的读取提到了循环外面。** 计数器用普通变量读，编译器认为循环里没人改它，SASS 里变成一条跳回自己的 `BRA`，第一个测试就卡死。要用 `volatile` 读，或者 `cuda::atomic_ref` 的 `load`。
- **整个块一起轮询，比只让 0 号线程轮询慢 3.3 倍**（0.177 对 0.053 ms）。轮询的请求数取决于 warp 数：约 7,000 个 warp 同时读 L2 的同一个地址，把访存通路堵住了。时间戳显示，和它们同处一个 SM 的干活的块，每一步都慢了 3 倍。整个块轮询时每轮睡 1 µs 也没用；只让 0 号线程轮询时，再加一个短 sleep 或指数退避，还能快约 5%。
- **计数器的清零时机。** 计数器必须等最后一个等待者通过之后才能清零（v1 为此加了第三个计数器），否则晚到的块会永远等下去。

## v2：online softmax

真正有效的一步，是把求 max 和求指数和合成一遍，这就是 online softmax。每个块先算出自己的部分结果 $(m_i, s_i)$：$m_i$ 是块内最大值，$s_i = \sum e^{x - m_i}$ 是以它为基准的指数和。多个部分结果合并时，要先换算到同一个最大值：

$$
M = \max_i m_i, \qquad S = \sum_i s_i \, e^{m_i - M}
$$

于是 kernel 只需要 2 × 1,954 个块：前一半各自求 $(m_i, s_i)$，最后到达的块把它们合并成全局的 $(M, S)$，写进显存后用 release 语义发布一个标志；后一半的块用 acquire 语义等到这个标志，再做归一化。块内的合并也是同一个公式，warp 0 把 8 个 warp 的部分结果合起来：

```cpp
my_max = (lane_id < THREADS_PER_BLOCK / 32 ? tile_maxes[lane_id] : -FLT_MAX);
my_sum = (lane_id < THREADS_PER_BLOCK / 32 ? tile_sums[lane_id] : 0.0f);
auto new_max = warp_reduce_max(my_max);
auto new_sum = warp_reduce_sum(my_sum * expf(my_max - new_max));  // 很容易写错
```

最后一个块合并全局结果、发布标志，等待的块只让 0 号线程 acquire，再用 `__syncthreads()` 放行整个块：

```cpp
// 最后一个块：写好全局的 max 和 sum，再用 release 发布
g_max = new_max;
g_sum = new_sum;
device_atomic(g_done_blocks).store((unsigned int)-1, cuda::memory_order_release);

// 归一化的块：0 号线程 acquire，等到之后全块一起算
if (threadIdx.x == 0) {
    while (device_atomic(g_done_blocks).load(cuda::memory_order_acquire) != (unsigned int)-1) {
        __nanosleep(100);
    }
}
__syncthreads();
if (idx < N) {
    output[idx] = expf(input[idx] - g_max) / g_sum;
}
```

本地 kernel 本身 31.5 µs，比 v0 三个 kernel 加起来少了约 5 µs；LeetGPU 0.04 ms，95.3 百分位，是这题最好的一次。要说明的是，v2 的后一半块同样是自旋等待，同样依赖块的调度顺序；它变快是因为少了一次跨块规约，而不是自旋这个办法变好了。

这个合并公式很容易写错，我错了好几次：

- **指数的方向连续两次写反**，写成了 $e^{M - m_i}$。补位的 lane 上 m = −FLT_MAX，结果溢出成 inf，0 × inf 让全部输出变成 NaN。
- **最后一个块汇总时，直接把各块的部分和相加**，没有先换算到同一个最大值。性能测试里最差的元素有 6% 的相对误差，但所有输出都小于 4e-5，atol = 1e-5 把误差盖住了，测试照样判通过。这是最危险的一种错：测试通过不等于算对了。
- **网格大小写成了 `2 * (N + 255) / 256`。** 按运算符优先级，N = 2048 时得到 17 个块而不是 16 个，前后两半的块数对不上，计数器在多次调用之间就乱了。
- **归一化的块原来每个 warp 计数一次**，同一个地址上有约 1.5 万次原子操作；改成每块计数一次后，从约 0.058 ms 降到 0.033 ms。

release / acquire 有两种写法，都正确：`__threadfence()` 编译成 `MEMBAR.SC.GPU`（等待的一方还要加 `CCTL.IVALL` 作废 L1）；`cuda::atomic_ref` 的 release 编译成 `MEMBAR.ALL.GPU` 加 `ST.STRONG.GPU`，acquire 编译成 `LD.STRONG.GPU` 加 `CCTL.IVALL`。后者快 2–3%，和噪声差不多，但意图写得更清楚。

## v3：`__reduce_max_sync`

A100 上有一条 warp 内规约的指令 `__reduce_max_sync`，一条 `REDUX` 就能求出 32 个数的最大值，但它只支持整数。float 可以先映射成保序的整数：正数保持原来的位，负数把低 31 位取反，这样有符号整数的大小顺序就和 float 一致，再映射一次就还原：

```cpp
__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return i ^ ((i >> 31) & 0x7fffffff);
}

__inline__ __device__ float warp_reduce_max(float my_max) {
    return ordered_int_to_float(__reduce_max_sync(0xffffffff, float_to_ordered_int(my_max)));
}
```

warp 内求 max 快了 2.3 倍（每次从 151.5 降到 66.8 个周期），整个 kernel 却只快了约 1 µs（3%）：每个块的关键路径上只有两次 warp max。求和没法这样做，`__reduce_add_sync` 也只支持整数。LeetGPU 上这一版是 0.06 ms、82.3 百分位，比 v2 的单次提交还差，但 0.01 ms 的分辨率下分不清是不是噪声。

再把 `expf` 换成 `__expf`、除法换成 `__fdividef`，没有收益：FP32 的 `expf` 本身就是一条 `MUFU.EX2` 加几条范围归约指令，全题约 100 万次指数，换成快速版理论上只省约 0.2 µs。实测反而慢了约 4 µs，原因还没查清；一个可能是干活的块变快之后，归一化的块更早开始轮询，拖慢了关键路径上最后那次合并。

## 和 FlashAttention 的关系

注意力里的 softmax 是按行做的：每一行由一个块在 K/V 的分块上顺序做 online softmax，每处理一块就用上面的公式更新 (m, l) 并缩放累加的输出，最后在寄存器里做一次 O /= l，不需要跨块同步。只有一行的 K/V 被拆给多个块时（split-KV，也就是 Flash-Decoding），才需要跨块合并。FlashAttention-2 的做法是再发射一个 `flash_fwd_splitkv_combine_kernel`，用 log-sum-exp 的形式做同样的合并，靠的是 kernel 边界，而不是轮询。

## 小结

1. **先看瓶颈在哪。** 4 MB 的数据，带宽只要两三微秒，时间全花在同步上。
2. **自旋等待代替不了 kernel 边界。** kernel 边界只要几微秒；自旋等待的块占着 SM，还依赖 CUDA 不保证的调度顺序，写对也难。
3. **online softmax 把两次规约合成一次**，是这题唯一明显的提速。它的合并公式就是 FlashAttention 和 Flash-Decoding 里用的那个。
4. **测试通过不等于算对了。** 合并时漏了换算，误差 6%，但输出太小，被 atol 盖住了。
5. **局部快了 2.3 倍，整体只快 3%。** 优化前先看它在关键路径上占多少。

下一篇是 RMS Normalization，同样是一次全局规约加一次逐元素运算。
