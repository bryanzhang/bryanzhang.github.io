---
title: "LeetGPU CUDA 练习（1）：向量加法，从 0.41 ms 到 0.20 ms"
date: 2026-11-18
migrated: 2026-12-08
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/506031878/"
  note: "本文补充了 11/27 的两次提交和事后的分析。"
draft: false
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel"]
summary: "LeetGPU 第一题：在 A100 上做向量加法，从每线程 1 个 float 的 0.41 ms，到 float4 加交错访问的 0.20 ms（约 1.5 TB/s，峰值带宽的 75%）。让每个线程连续读 4 个 float4 反而变慢，原因是访存不再合并。"
---

{{< series-nav >}}

这个系列记录我在 [LeetGPU](https://leetgpu.com) 上做 CUDA 题的过程，一题一篇：每一版改了什么、快了多少、为什么。LeetGPU 是一个在线 CUDA 题库：写好 `solve()` 提交，它在云上的 GPU（我选的是 A100 80GB）上跑功能测试和性能测试，给出耗时，以及这个耗时在所有提交里的百分位。

从第三题起，我在租来的 A100 上为每道题搭了本地评测，代码和每一版的提交历史都在 <https://github.com/bryanzhang/leetgpu-cuda>。这一题做得早，代码直接放在文中。

## 题目和上限

题目：`C[i] = A[i] + B[i]`，float32，函数签名是 `extern "C" void solve(const float* A, const float* B, float* C, int N)`，三个指针都在显存上。性能测试 N = 25,000,000。

动手之前先算上限。每个元素读 A、B 各 4 字节，写 C 4 字节，一共 300 MB；只有一次加法，算术强度约 0.08 FLOP/字节，远低于 A100 的拐点（FP32 19.5 TFLOPS ÷ 2.0 TB/s ≈ 10 FLOP/字节）。所以这题只看访存：A100 80GB 的峰值带宽约 2.0 TB/s（SXM 版 2,039 GB/s，PCIe 版 1,935 GB/s，LeetGPU 没说是哪种），300 MB 最快也要约 0.15 ms。

下面的有效带宽都按 300 MB ÷ 耗时计算，占比按 2.0 TB/s 算：

| 版本 | 改动 | 耗时 | 百分位 | 有效带宽 | 占峰值 |
|---|---|---|---|---|---|
| v0 | 每线程 1 个 float，每块 256 线程；`solve` 里调了 `cudaDeviceSynchronize()` | 0.41 ms | 3.0 | 0.73 TB/s | 37% |
| v1 | 每线程 1 个 `float4`，尾部单独处理；去掉 `cudaDeviceSynchronize()` | 0.21 ms | 78.6 | 1.43 TB/s | 71% |
| v2 | 每线程 2 个 `float4`，一个线程读连续地址 | 0.20 ms | 84.7 | 1.50 TB/s | 75% |
| v3 | 每线程 4 个 `float4`，一个线程读连续地址 | 0.24 ms | 11.8 | 1.25 TB/s | 62% |
| v4 | v2，每块改成 1024 线程 | 0.20 ms | 84.3 | 1.50 TB/s | 75% |
| v5 | 每线程 4 个 `float4`，交错访问（11/27） | 0.20 ms | 87.3 | 1.50 TB/s | 75% |
| v6 | 每线程 8 个 `float4`，交错访问，每块 1024 线程（11/27） | 0.20 ms | 89.6 | 1.50 TB/s | 75% |

## v0：基线

最直接的写法，一个线程算一个元素：

```cpp
__global__ void vector_add(const float* A, const float* B, float* C, int N) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    vector_add<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, N);
    cudaDeviceSynchronize();
}
```

0.41 ms，3.0 百分位，只用到峰值带宽的 37%。

## v1：换成 float4

每个线程用一条 `float4` 指令读 16 字节，读、算、写各一次，处理 4 个元素；N 不是 4 的倍数时，剩下的元素由前几个线程逐个处理：

```cpp
int tid = blockIdx.x * blockDim.x + threadIdx.x;
int n4 = N / 4;
if (tid < n4) {
    float4 a = reinterpret_cast<const float4*>(A)[tid];
    float4 b = reinterpret_cast<const float4*>(B)[tid];
    float4 c;
    c.x = a.x + b.x; c.y = a.y + b.y; c.z = a.z + b.z; c.w = a.w + b.w;
    reinterpret_cast<float4*>(C)[tid] = c;
}
// 处理 N 不能被 4 整除时的尾部
int tail = N - n4 * 4;
if (tid < tail) {
    int idx = n4 * 4 + tid;
    C[idx] = A[idx] + B[idx];
}
```

0.21 ms，百分位从 3.0 跳到 78.6，18 个寄存器。耗时减半，但这一版同时去掉了 `solve` 里的 `cudaDeviceSynchronize()`，两处改动各占多少，我没有做对照，分不清。

## v2 和 v3：每个线程多干点活

v2 让每个线程处理 2 个 `float4`，读第 `2*tid` 和 `2*tid+1` 个：0.20 ms，84.7 百分位，略好一点。

v3 加到 4 个，读第 `4*tid` 到 `4*tid+3` 个：

```cpp
int n16 = N / 16;
if (tid < n16) {
    float4 a    = reinterpret_cast<const float4*>(A)[4 * tid];
    float4 aa   = reinterpret_cast<const float4*>(A)[4 * tid + 1];
    float4 aaa  = reinterpret_cast<const float4*>(A)[4 * tid + 2];
    float4 aaaa = reinterpret_cast<const float4*>(A)[4 * tid + 3];
    // B 同理；相加后按同样的下标写回 C
}
```

结果反而慢到 0.24 ms，百分位掉到 11.8。

原因在访存合并。GPU 按 warp（32 个线程）执行，同一条读指令里，32 个线程的地址越连续，需要的内存事务越少。v3 的第一条读指令里，线程 0 读第 0 个 `float4`，线程 1 读第 4 个，相邻线程的地址相差 64 字节，一条指令成了跨步访问；v2 相差 32 字节，问题轻一些。

这个解释是 11/27 用 v5 验证的：每个线程的工作量和 v3 完全一样，只改下标，就回到了 0.20 ms（见下文）。具体吃亏在 L1 还是 L2，LeetGPU 上拿不到 Nsight Compute 的数据，没有量过。

## v4：块大小改成 1024

在 v2 上把每块从 256 线程改成 1024：0.20 ms，84.3 百分位，没有变化。访存瓶颈的 kernel，只要每个 SM 上驻留的 warp 足够多、能同时发出足够多的读请求，块大小影响不大。

## v5 和 v6：交错访问

11/27 回头补做。v5 每个线程仍然处理 4 个 `float4`，但第 k 次读第 `tid + k * n16` 个，同一条读指令里相邻线程读相邻的 16 字节：

```cpp
float4 a    = reinterpret_cast<const float4*>(A)[tid];
float4 aa   = reinterpret_cast<const float4*>(A)[tid + n16];
float4 aaa  = reinterpret_cast<const float4*>(A)[tid + 2 * n16];
float4 aaaa = reinterpret_cast<const float4*>(A)[tid + 3 * n16];
```

0.20 ms，87.3 百分位。v6 再加到每线程 8 个，改成循环展开的写法，这是最后的版本：

```cpp
__global__ void vector_add_float4(const float* __restrict__ A, const float* __restrict__ B,
                                  float* C, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n32 = N / 32;

    if (tid < n32) {
        float4 a[8], b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a[i] = reinterpret_cast<const float4*>(A)[tid + i * n32];
            b[i] = reinterpret_cast<const float4*>(B)[tid + i * n32];
        }
        float4 c[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            c[i].x = a[i].x + b[i].x;
            c[i].y = a[i].y + b[i].y;
            c[i].z = a[i].z + b[i].z;
            c[i].w = a[i].w + b[i].w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<float4*>(C)[tid + i * n32] = c[i];
        }
    }

    // 处理 N 不能被 32 整除时的尾部
    int tail = N - n32 * 32;
    if (tid < tail) {
        int idx = n32 * 32 + tid;
        C[idx] = A[idx] + B[idx];
    }
}

extern "C" void solve(const float* A, const float* B, float* C, int N) {
    if (N <= 0) return;
    constexpr int threads = 1024;
    int n32 = N / 32;
    int blocks = (n32 + threads - 1) / threads;
    blocks = blocks > 0 ? blocks : 1;
    vector_add_float4<<<blocks, threads>>>(A, B, C, N);
}
```

0.20 ms，89.6 百分位，是这题最好的一次。

写 v6 时踩了两个坑：一是复制粘贴时把下标里的 `+` 写成了 `*`，越界写；二是先在 `float*` 上做偏移再转成 `float4*`，写成了 `(A + i * n32)` 这样，偏移是按 float 而不是按 `float4` 算的，地址不再 16 字节对齐，报非法访问。改成先转 `float4*`、统一用 `float4` 的下标就好了。

## 小结

1. **先算上限。** 向量加每个元素只做一次加法、读写 12 字节，是纯粹的访存瓶颈。0.20 ms 对应约 1.5 TB/s，是峰值带宽的 75%；理论下限约 0.15 ms。
2. **`float4` 让每条指令搬 16 字节**，指令数降到四分之一。这是最大的一步，但 v1 同时去掉了 `cudaDeviceSynchronize()`，功劳没分清。
3. **让每个线程多干活时，下标要交错。** 一个线程读连续的几个 `float4`，同一条指令里相邻线程的地址就隔开了，访存不再合并；v3 和 v5 工作量相同，一个 0.24 ms，一个 0.20 ms。
4. **到了带宽附近，再加工作量、调块大小都没用。** v2、v4、v5、v6 都是 0.20 ms。LeetGPU 的耗时分辨率是 0.01 ms（约 5%），这几版在耗时上分不出高低；百分位从 84.7 涨到 89.6，说明后几版可能略快，但同一份代码重复提交的波动有多大，我没测过。

还没做的：只去掉 `cudaDeviceSynchronize()` 的对照实验；看排行榜上 A100 最快能到多少，判断 0.20 ms 离上限还有多远；块数固定（比如 SM 数的 4–8 倍）的 grid-stride 写法。

下一篇是同属逐元素算子的 SwiGLU。
