---
title: "LeetGPU CUDA 练习（3）：规约，只发 64 个块反而最快"
date: 2026-11-27T20:26:00+08:00
migrated: 2026-12-08
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/506988765/"
  note: "本文补充了本地评测的数据和事后的分析。"
draft: false
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "规约"]
summary: "N 个 float 求和，从 shared memory 树形规约的 0.08 ms 到 0.03 ms（95.7 百分位）：float4 向量化、加载时先累加、warp shuffle，最后只发 64 个块、让每个线程有 16 个读请求在路上。还有一串调试时踩过的坑。"
---

{{< series-nav >}}

第三题是规约：N 个 float 求和。做到一半，LeetGPU 当天的提交次数用完了，我就在租来的 A100 上搭了一个本地评测，用和 LeetGPU 相同的功能测试和性能测试，另外给出 L2 热 / 冷两种计时、ptxas 的寄存器和 shared memory 用量、CUPTI 测的理论占用率，还能用 compute-sanitizer 查越界。代码和每一版都在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/reduction>。

本地的卡是 A100 PCIe 40GB（1,555 GB/s），LeetGPU 是 A100 80GB，所以本地的数字只用来比较版本之间的快慢。

## 题目和上限

签名是 `extern "C" void solve(const float* input, float* output, int N)`，`output` 只有一个 float，而且是 `torch.empty(1)` 分配的，内容未初始化；求和必须全程在 GPU 上做。判定标准是和双精度求和的结果相比，误差不超过 1e-5 + 1e-5 × |参考值|。性能测试 N = 4,194,304，数值在 [0, 1000) 均匀分布。

读 16 MB，按 A100 80GB 约 2.0 TB/s 算，搬完约 8 µs。规模介于第一题的向量加法（300 MB，带宽瓶颈）和第二题的 SwiGLU（600 KB，固定开销瓶颈）之间，两头都要顾。另外 16 MB 能整个放进 A100 的 40 MB L2，所以本地分别测了“L2 热”（连续调用，数据还在 L2 里）和“L2 冷”（每次调用前清空 L2）两种情况。

| 版本 | 改动 | 寄存器 / shared | 本地 L2 热 / 冷 | LeetGPU | 百分位 |
|---|---|---|---|---|---|
| v0 | 每线程 1 个 float，每块 256 线程，shared memory 树形规约，块间 `atomicAdd` | 10 / 1024 B | 0.0788 / 0.0809 ms | 0.08 ms | 52.8 |
| v1 | 每线程读 1 个 `float4`，shared memory 存 `float4` 做树形规约 | 18 / 4096 B | 0.0420 / 0.0451 ms | 0.05 ms | 74.9 |
| v2 尝试 | 树形规约到 32 份后，warp 0 用 shared memory 上的 `atomicAdd` 汇总：变慢，回退 | 18 / 4096 B | | 0.08 ms | 48.0 |
| v2 | 加载时先把 `float4` 的 4 个数加起来，shared memory 只存 256 个 float，warp 0 汇总 | 34 / 1024 B | 0.0297 / 0.0358 ms | 0.05 ms | 79.1 |
| v3 | warp 内用 `__shfl_xor_sync` 蝶形规约，shared memory 只存每个 warp 的部分和，每块 512 线程 | 24 / 64 B | 0.0236 / 0.0328 ms | 0.04 ms | 85.6 |
| v4 | 每块 1024 线程，每线程 16 个 `float4`、交错访问，整个网格只有 64 个块 | 32 / 128 B | 0.0205 / 0.0307 ms | 0.03 ms | 95.7 |

LeetGPU 的耗时只显示到 0.01 ms，在这个规模上分辨率约 30%，所以主要看百分位和本地计时。

## v0：树形规约加块间原子加

每个块把自己负责的 256 个数放进 shared memory，两两相加，一轮减半；块内的和由线程 0 用 `atomicAdd` 加到 `output` 上。`output` 没有初始化，所以 kernel 之前先用 `cudaMemsetAsync` 清零：

```cpp
__global__ void reduce_sum_tree_in_block(const float* input, float* output, int N) {
    __shared__ float tile_sums[NUM_THREADS];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    tile_sums[threadIdx.x] = (idx < N ? input[idx] : 0.0);
    __syncthreads();

    // reduce in block
    #pragma unroll
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        auto mask = (stride * 2 - 1);
        if ((idx & mask) == 0) [[unlikely]] {
            tile_sums[threadIdx.x] += tile_sums[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, tile_sums[0]);
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int num_threads = NUM_THREADS;
    int blocks = (N + num_threads - 1) / num_threads;
    cudaMemsetAsync(output, 0, sizeof(float));
    reduce_sum_tree_in_block<<<blocks, num_threads>>>(input, output, N);
}
```

16,384 个块，LeetGPU 0.08 ms，52.8 百分位。

## v1：换成 float4

每个线程用一条 `float4` 读 4 个数，shared memory 里也存 `float4`，树形规约时 4 个分量各加各的，最后线程 0 把 4 个分量加起来再原子加。读指令少了四分之三，块数从 16,384 降到 4,096，块间的 `atomicAdd` 也少了四分之三。本地从 0.0788 降到 0.0420 ms，LeetGPU 0.05 ms，74.9 百分位。

向量化路径要求 N 是 1024（256 线程 × 4）的倍数，否则退回 v0 的朴素版。

## v2：先试了一个更慢的写法

想减少块内的同步次数：树形规约只做到剩 32 份，再让第一个 warp 把它们汇总。第一次的写法是让 warp 0 的 31 个线程都往 `tile_sums[0]` 上原子加：

```cpp
// reduce in warp
if (threadIdx.x < 32) {
    if (threadIdx.x > 0) [[likely]] {
        float4 v = tile_sums[threadIdx.x * (NUM_THREADS / 32)];
        atomicAdd(&tile_sums[0].x, v.x);
        atomicAdd(&tile_sums[0].y, v.y);
        atomicAdd(&tile_sums[0].z, v.z);
        atomicAdd(&tile_sums[0].w, v.w);
    }
    __syncthreads();
    if (threadIdx.x == 0) [[unlikely]] {
        float4 v = tile_sums[0];
        atomicAdd(output, v.x + v.y + v.z + v.w);
    }
}
```

反而慢到 0.08 ms，48.0 百分位。当时我猜是 warp 0 读 shared memory 时的 bank 冲突，现在看不太对：bank 冲突说的是同一个 warp 访问落在同一个 bank 的不同地址；而这里是 31 个线程对同一个地址做原子加，4 个分量一共 124 次，同一地址的原子操作只能一个一个排队执行，这个解释更可能（没有单独验证）。另外这版把 `__syncthreads()` 放进了 `if (threadIdx.x < 32)`，只有部分线程执行到，属于未定义行为。

正式的 v2 换了思路：加载时就在寄存器里把 `float4` 的 4 个数加起来，shared memory 只存 256 个 float；然后 warp 0 的每个线程交错读 8 个数求和，最后线程 0 把这 32 个部分和加起来：

```cpp
float4 v = input4[idx];
tile_sums1[threadIdx.x] = v.x + v.y + v.z + v.w;  // reduce when loading
__syncthreads();

if (threadIdx.x < 32) [[unlikely]] {
    float sum = 0.0f, v[NUM_THREADS / 32];
    #pragma unroll
    for (int i = 0; i < NUM_THREADS / 32; ++i) {  // interleave to reduce bank conflicts.
        v[i] = tile_sums1[threadIdx.x + i * 32];
    }
    #pragma unroll
    for (int i = 0; i < NUM_THREADS / 32; ++i) {
        sum += v[i];
    }
    tile_sums1[threadIdx.x] = sum;
    if (threadIdx.x == 0) [[unlikely]] {
        // 线程 0 读出这 32 个部分和，相加后 atomicAdd 到 output
    }
}
```

本地 0.0297 / 0.0358 ms，LeetGPU 0.05 ms，79.1 百分位。

## v3：warp shuffle

warp 内的规约不必经过 shared memory：`__shfl_xor_sync` 直接在 32 个线程的寄存器之间交换数据，5 步蝶形交换后每个线程都拿到整个 warp 的和：

```cpp
__inline__ __device__ float warp_reduce_sum(float my_sum) {
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 16);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 8);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 4);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 2);
    my_sum += __shfl_xor_sync(0xffffffff, my_sum, 1);
    return my_sum;
}
```

每个 warp 先在寄存器里规约，shared memory 里只存每个 warp 的部分和（512 线程是 16 个 float，64 字节），整个块只同步一次，然后第一个 warp 再用 shuffle 把这 16 个数加起来。寄存器从 34 降到 24。本地 0.0236 / 0.0328 ms，LeetGPU 0.04 ms，85.6 百分位；每块 256 线程时是 86.0，两者的差别在噪声以内。

## v4：只发 64 个块

最后一步调每个线程的工作量：每块 1024 线程，每个线程读 16 个 `float4`，第 i 次读第 `idx + i * (N / 64)` 个，同一条读指令里相邻线程读相邻的 16 字节：

```cpp
float4 vs[LOAD_VS];  // LOAD_VS = 16
#pragma unroll
for (int i = 0; i < LOAD_VS; ++i) {
    vs[i] = input4[idx + i * (N / (4 * LOAD_VS))];
}
float my_sum = 0.0;
#pragma unroll
for (int i = 0; i < LOAD_VS; ++i) {
    my_sum += vs[i].x + vs[i].y + vs[i].z + vs[i].w;
}
my_sum = warp_reduce_sum(my_sum);
```

64 个块 × 1024 线程 × 16 个 `float4`，正好覆盖整个 16 MB。本地 0.0205 / 0.0307 ms，LeetGPU 0.03 ms，95.7 百分位，是这题最好的一次。每线程 8 个和 16 个 `float4` 差不多。

有意思的是占用率报告：A100 有 108 个 SM，这个配置只用上了 64 个，GPU fill 只有 29.6%，却是最快的。因为每个线程一开始就同时发出 16 个读请求，所有数据几乎一次性在路上了。和第一题的结论一样：访存瓶颈下，要看同时在途的字节数，而不是占用率高不高、用上了几个 SM。

## 时间花在哪里

本地 v4 在 L2 热时，`solve()` 一共 0.0205 ms，其中 kernel 本身只有 0.0119 ms，剩下约 8.6 µs 是 memset、kernel 发射和同步的固定开销，占四成多。L2 冷时扣掉同样的开销，kernel 大约 0.022 ms，约 760 GB/s，是这张卡峰值的一半左右（估算）。所以两头都还有空间：一是去掉 memset，用“最后一个完成的块收尾”直接写 `output`；二是进一步提高 DRAM 带宽利用率。

还有两个局限要说清楚：

- **快速路径只覆盖性能测试。** v4 只在 N 是 65,536 的倍数时走向量化路径，8 个功能测试全都走朴素版。这对 LeetGPU 计分没有影响，但不是一个通用的实现；通用版要用 grid-stride 循环加尾部处理。
- **结果不可复现。** 块间用 `atomicAdd`，浮点加法的顺序每次不同，同一份代码每次运行的结果低位也不同。各版在性能测试上的误差在 128 到 1,540 之间，容差约 2.1 万。要可复现，就用两趟规约：第一趟每块写一个部分和，第二趟用一个块把它们加起来。

## 踩过的坑

这题调试花的时间比优化还多：

- **v0**：用普通的 `<<<>>>` 发射，kernel 里却调用了 cooperative groups 的 `grid.sync()`，直接崩溃。
- **v0**：`__syncthreads()` 放在了各线程循环次数不同的循环里。
- **v0**：外层的 `if (idx < N)` 把补 0 也挡住了，最后一个块读到了 shared memory 里上一个 kernel 留下的值，输入只有一个 42 时算出了 138.5。
- **v0**：一开始让块 0 给 `output` 清零，它和其他块的 `atomicAdd` 之间有竞争；改成在 kernel 之前 `cudaMemsetAsync`。
- **v3 改成 512 线程时**：快速路径的条件还写死成 `N % 1024`，N = 1024 时线程 256–511 越界读。本地评测居然通过了，因为缓冲区后面恰好是 0；LeetGPU 上读到了 PyTorch 缓存分配器里相邻张量的数据，全 0 的输入算出了 67。compute-sanitizer 的 memcheck 能直接定位到这一行。从后面的题开始，我的评测程序都在输入前后放了保护区，让越界读在本地也一定失败。
- **v4 初版**：每线程读 2 个 `float4`，块的起点却没乘 2，相邻块的读取范围重叠。功能测试不走快速路径，性能测试的输入又是均匀分布，结果只差 0.02%，看起来“差不多对”。随机均匀的输入很容易掩盖这类 bug。
- **工具的盲区**：compute-sanitizer 的 initcheck 只查显存，不查 shared memory 是否初始化；租来的容器没有性能计数器权限，Nsight Compute 用不了，占用率只能算理论值。

## 写这篇时回头看代码，又发现两处

- **v2 少了 `__syncwarp()`。** warp 0 的 32 个线程先把各自的部分和写进 shared memory，线程 0 紧接着去读别的线程写的值，中间没有同步。Volta 之后 warp 内的线程可以独立调度，严格来说这里要加 `__syncwarp()` 才能保证读到的是写完的值。
- **v3 的 shuffle 掩码不对。** 每块 512 线程时只有 16 个 warp，第一个 warp 里只有 lane 0–15 进入汇总的分支，却用全 1 的掩码 `0xffffffff` 调用 `__shfl_xor_sync`。掩码里的每个线程都必须执行到这条指令，否则是未定义行为；这里交换的对象恰好都在 0–15 之内，所以结果是对的。正确的写法是让 32 个 lane 都参与，多出来的 lane 用 0 补位。v4 每块 1024 线程、正好 32 个 warp，32 个 lane 都会进入分支，没有这个问题。

## 小结

1. **先在寄存器里加，再在 warp 内用 shuffle 加，最后才用 shared memory。** shared memory 只存每个 warp 的一个数，整个块只同步一次。
2. **访存瓶颈看在途字节数。** 64 个块、只用上六成的 SM，反而最快。
3. **块间 `atomicAdd` 简单，但结果不可复现**，还需要一次 memset；两趟规约或“最后一个块收尾”是更好的做法。
4. **本地评测很值得搭。** 不受提交次数限制，能看到 L2 热 / 冷、寄存器、占用率，还能跑 compute-sanitizer；上面一半的 bug 都是在本地查出来的。

下一篇是点积（Dot Product），同一套规约代码，把乘法融合进加载。
