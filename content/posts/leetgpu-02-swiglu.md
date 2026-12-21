---
title: "LeetGPU CUDA 练习（2）：SwiGLU，寄存器少了三成，耗时一点没变"
date: 2026-11-27
migrated: 2026-12-08
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/506959623/"
  note: "本文补充了事后的分析。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel"]
summary: "第二题还是逐元素算子，但性能测试只有 600 KB，耗时基本是启动和同步的固定开销：0.05 ms 到 0.03 ms，只用到峰值带宽的 1%。换成快速除法后寄存器从 94 降到 64，耗时不变，因为整个 kernel 只有 7 个块。"
---

{{< series-nav >}}

第二题 SwiGLU 和上一篇的向量加法一样是逐元素算子，但规模小了几百倍，上一篇的经验在这里大多不管用。这题我也是直接在 LeetGPU 上做的，没有本地评测；提交过的四个版本原样放在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/swish-gated-linear-unit>。

## 题目和上限

SwiGLU 是 Llama 这类模型 FFN 里的激活函数。题目把两路输入拼在一个数组里：长度为 N 的 `input`，前一半是 x1，后一半是 x2，输出

$$
\text{output}[i] = \text{SiLU}(x_1[i]) \cdot x_2[i], \quad \text{SiLU}(x) = \frac{x}{1 + e^{-x}}
$$

函数签名是 `extern "C" void solve(const float* input, float* output, int N)`，容差 atol 1e-4、rtol 1e-5。性能测试 N = 100,000，输入在 [−100, 100] 均匀分布。

先算规模：读 10 万个 float（400 KB），写 5 万个（200 KB），一共 600 KB，A100 的 40 MB L2 都装得下；按约 2.0 TB/s 的峰值带宽，搬完只要 0.3 µs 左右。而实际测到的耗时是 30–50 µs，所以这道题的耗时几乎全是固定开销：kernel 启动、同步、计时本身。这和上一篇 300 MB 的向量加法完全不同。

| 版本 | 改动 | 寄存器 | 耗时 | 百分位 |
|---|---|---|---|---|
| v0 | 每线程 1 个 float，每块 256 线程（196 个块），IEEE 除法，`solve` 里调 `cudaDeviceSynchronize()` | 没记录 | 0.05 ms | 2.2 |
| v1 | 每线程 8 个 `float4`、交错访问，每块 256 线程（7 个块），仍是 IEEE 除法 | 94 | 0.04 ms | 45.3 |
| v2 | 除法换成 `__fdividef` | 64 | 0.04 ms | 13.6 |
| v3 | 去掉 `res` 数组、直接复用 x2；同时注释掉了 `cudaDeviceSynchronize()` | 64 | 0.03 ms | 86.9 |

最好的 0.03 ms 折合约 20 GB/s，只有峰值带宽的 1%。

## v0：朴素版

```cpp
__global__ void swiglu_kernel(const float* input, float* output, int halfN) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < halfN) {
        auto x1 = input[idx], x2 = input[idx + halfN];
        output[idx] = x1 / (1 + __expf(-x1)) * x2;
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int halfN = N / 2;
    int threadsPerBlock = 256;
    int blocksPerGrid = (halfN + threadsPerBlock - 1) / threadsPerBlock;

    swiglu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, halfN);
    cudaDeviceSynchronize();
}
```

指数用的已经是快速版的 `__expf`，除法还是普通的 `/`。0.05 ms，2.2 百分位。

## v1：照搬上一篇的套路

上一篇在向量加法上最有效的是 `float4` 加交错访问，于是照搬：每个线程处理 8 个 `float4`，第 i 次读第 `i * n32 + idx` 个，同一条读指令里相邻线程读相邻的 16 字节。

```cpp
__global__ void swiglu_kernel(const float* input, float* output, int halfN) {
    auto idx = blockIdx.x * blockDim.x + threadIdx.x;
    auto n32 = halfN / 32;
    const float4* i4_left = (float4*)input;
    const float4* i4_right = (float4*)(input + halfN);
    float4* o4 = (float4*)output;

    if (idx < n32) {
        float4 x1[8], x2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            x1[i] = i4_left[i * n32 + idx];
            x2[i] = i4_right[i * n32 + idx];
        }
        float4 res[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            res[i].x = x1[i].x / (1 + __expf(-x1[i].x)) * x2[i].x;
            res[i].y = x1[i].y / (1 + __expf(-x1[i].y)) * x2[i].y;
            res[i].z = x1[i].z / (1 + __expf(-x1[i].z)) * x2[i].z;
            res[i].w = x1[i].w / (1 + __expf(-x1[i].w)) * x2[i].w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o4[i * n32 + idx] = res[i];
        }
    } else {
        idx = idx + 31 * n32;  // -n32 + 32 * n32;
        if (idx < halfN) {
            auto x1 = input[idx], x2 = input[idx + halfN];
            output[idx] = x1 / (1 + __expf(-x1)) * x2;
        }
    }
}
```

两个细节：

- **尾部**：前 n32 个线程覆盖前 32·n32 个元素，剩下不足 32 个的元素交给多发射的线程，第 n32 + j 个线程处理第 32·n32 + j 个元素，也就是代码里的 `idx + 31 * n32`。N = 100,000 时，n32 = 1,562，尾部 16 个元素，一共 1,578 个线程，7 个块。
- **对齐**：x2 从 `input + halfN` 开始，要按 `float4` 读，halfN 就必须是 4 的倍数，否则地址不是 16 字节对齐。所以 `solve` 里先判断，N 是奇数或 halfN 不是 4 的倍数时退回 v0 的朴素 kernel。功能测试里 N = 2、42、6、4 的几组都走朴素版。

结果 0.04 ms，45.3 百分位，但寄存器用到了 94 个。

## v2：快速除法，寄存器少了三成

把 `x / (1 + __expf(-x))` 换成 `__fdividef(x, 1 + __expf(-x))`：

```cpp
res[i].x = __fdividef(x1[i].x, 1 + __expf(-x1[i].x)) * x2[i].x;
```

寄存器从 94 降到 64，耗时还是 0.04 ms，百分位反而从 45.3 掉到 13.6。

寄存器为什么少：普通的 `/` 在 PTX 里是 `div.rn.f32`，要求按 IEEE 正确舍入，ptxas 把它展开成倒数近似加牛顿迭代，外加一段处理非规格化数的慢速路径；`__fdividef` 生成 `div.approx.f32`，只是倒数近似加一次乘法。精度上，`__fdividef` 在分母落在 2^126 到 2^128 之间时返回 0，对应这里 x 小于约 −87；这时 SiLU 的精确值本来就接近 0，在容差之内。

耗时为什么没变：按理论占用率算，94 个寄存器时每个 warp 占 3,072 个（按 256 向上取整），一个 SM 的 65,536 个寄存器只够 21 个 warp，也就是 2 个 256 线程的块；64 个寄存器时能放 4 个块。但这个 kernel 一共只有 7 个块，A100 有 108 个 SM，每个 SM 最多分到 1 个块，占用率根本不是瓶颈。

顺带一提，寄存器多的时候不能随手把块改大：每块 1024 线程时，94 × 1024 ≈ 9.6 万个寄存器，超过了一个 SM 的上限，kernel 根本发射不起来；`solve` 里不检查 `cudaGetLastError()` 的话，也不会有任何报错。

## v3：0.03 ms，但功劳多半不在改动本身

在 v2 上去掉 `res` 数组，直接把结果乘进 x2 再写回：

```cpp
x2[i].x *= __fdividef(x1[i].x, 1 + __expf(-x1[i].x));
// ...
o4[i * n32 + idx] = x2[i];
```

顺手把 `solve` 末尾的 `cudaDeviceSynchronize()` 注释掉了。结果 0.03 ms，86.9 百分位，是这题最好的一次。

但寄存器还是 64 个。编译器按每个值的存活范围分配寄存器，不看变量名，去掉 `res` 并不会省寄存器，生成的代码应该几乎一样。所以变快多半来自去掉了同步。可能的机制（推测）：如果 LeetGPU 在主机端用 CUDA event 包住 `solve()` 计时，`solve` 里多一次同步，结束的 event 就要晚几微秒才排进队列，在几十微秒的总耗时里很显眼。上一篇的 v0 到 v1 也同时去掉了同步，可能是同一个原因。这一点我还没有做对照实验。

## 小结

1. **先算规模，再决定往哪儿使劲。** 600 KB 的数据，带宽只用到 1%，时间都花在固定开销上。上一篇管用的“每线程多干活”，在这里只是把活挤到了 7 个 SM 上。最优配置取决于问题规模。
2. **寄存器少了、理论占用率高了，不等于会变快。** 块数比 SM 数还少的时候，占用率无关紧要。优化前先确认瓶颈在哪。
3. **`__fdividef` 比 `/` 省指令、省寄存器**，代价是分母极大时返回 0。用之前要确认这个误差在容差之内。
4. **`solve` 里不要加多余的 `cudaDeviceSynchronize()`。** 在这种微秒级的题上，它很可能就是 0.04 和 0.03 ms 的差别。
5. **这个规模下百分位噪声很大。** v1 和 v2 都显示 0.04 ms，百分位一个 45.3、一个 13.6，单次提交的百分位不要过度解读。

真实的大模型推理里，SwiGLU 一般不单独发一个 kernel，而是融合进 gate/up 投影矩阵乘法的 epilogue，省掉一次显存读写和一次 kernel 启动；剩下的启动开销，再用 CUDA Graphs 摊掉。

还没做的：v3 只加回 `cudaDeviceSynchronize()` 的对照提交；同一份 v3 重复提交几次，看百分位的波动；每线程 1 个 `float4`、每块 128 线程（98 个块），把 SM 用满，看能不能到 0.02 ms。

下一篇是规约（Reduction）。从那道题开始，我在租来的 A100 上搭了本地评测。
