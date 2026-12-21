---
title: "LeetGPU CUDA 练习（8）：INT4 量化矩阵乘，从 255 ms 到 0.92 ms，排行榜第三"
date: 2026-12-03T17:48:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507584611/"
  note: "本文补充了本地评测的数据和事后的分析。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "GEMM", "Tensor Core", "量化"]
summary: "W4A16 的 4096 方阵乘法：CUDA Core 版本做到 FP32 峰值的 72% 就到头了；换成 mma.sync，把权重留成整数、scale 乘在 FP32 累加器上并逐组修正，一步快了 6 倍；再做 cp.async 流水线、调 warp tile、用逐项拿掉的办法找瓶颈。本地 0.92 ms（Tensor Core 峰值的 48%），LeetGPU 1.07 ms，排行榜第 3。"
---

{{< series-nav >}}

第八题是 INT4 Weight-Only Quantized MatMul，也就是 W4A16：激活是 FP16，权重量化成 4 位整数，每组共用一个 scale。这是大模型推理里常见的权重量化格式。这一题我从 shared memory 分块一路做到了 Tensor Core 和多级流水线，前后 9 个版本，是这个系列最长的一篇。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/int4-weight-only-quantized-matmul>。

## 题目和上限

签名是 `extern "C" void solve(const __half* x, const uint8_t* w_q, const __half* scales, __half* y, int M, int N, int K, int group_size)`，计算 $y = x \cdot W^T$：

- x 是 M × K 的 FP16；
- W 是 N × K 的 INT4，两个权重打包成一个字节，高 nibble 在前，存的是 w + 8，所以 w = nibble − 8，范围 [−8, 7]；
- 每 group_size 个 k 共用一个 FP16 的 scale，$W[n][k] = (\text{nibble} - 8) \cdot s[n][k / \text{group\_size}]$。

参考答案在 FP32 里反量化再相乘，逐元素按 atol = rtol = 0.01 判定。累加必须用 FP32：用 FP16 累加，K = 128 的功能测试就过不了。

性能测试 M = N = K = 4096，group_size = 128：一次 137 GFLOP，读写数据一共只有约 72 MiB，是计算瓶颈。按 A100 的 Tensor Core 峰值（312 TFLOPS）一次至少 0.44 ms，按 FP32 CUDA Core（19.5 TFLOPS）至少 7 ms。功能测试里 K 最小到 4、group_size 最小到 2，所以快速路径只接 4096 这一个形状，其余都走朴素 kernel。

| 版本 | 做法 | 本地耗时 | LeetGPU |
|---|---|---|---|
| 朴素版 | 一个线程算一个输出 | 255 ms | |
| v0 | CUDA Core：shared memory 分块，16 × 16 线程、每线程 2 × 2 个输出 | 27.9 → 16.0 ms | |
| v1 | 每线程 8 × 8 个输出，XOR swizzle，128 位读 shared memory | 9.72 ms | |
| v3 | Tensor Core：`mma.sync.m16n8k16` + `ldmatrix`，权重留成整数，scale 乘在 FP32 累加器上 | 1.58 ms* | 1.97 ms，62.2 百分位 |
| v4 | `cp.async` double buffering | 1.09–1.11 ms* | |
| v5 | 每块 128 线程，每个 warp 算 64 × 64 | 1.04–1.05 ms* | |
| v6 | v4 加 3 级流水线和 fragment double buffering：寄存器 150 个，反而变慢 | 1.36 ms* | |
| v7 | v5 加 3 级流水线和 fragment double buffering | 1.033–1.039 ms* | |
| v8 | 每块开头算好 scale 的比值表，解码改用 `lop3` / `HFMA2` / `prmt` | 0.978–0.990 ms* | |
| v9 | 每块改成 256 × 128，解码好的权重被 256 行复用 | 0.918–0.920 ms* | 1.07 ms，排行榜第 3 |

本地是 A100 PCIe 40GB。带 * 的数字是把评测程序的预热改成至少 300 ms 之后测的：这张卡空闲时会降到 210 MHz，原来只预热 5 次调用，Tensor Core 版本 5 次才 10 ms 左右，频率还没升上来就开始计时，会慢约 40%，波动 7–15%（v3 在原来的评测程序上测出来是 2.60 ms）。v0、v1 每次调用就要十几到几十毫秒，受影响很小。

v9 本地约 150 TFLOPS，是 Tensor Core 峰值的 48%。LeetGPU 排行榜上第 1 名 0.7987 ms，第 2 名 0.8764 ms，我是 1.0743 ms，排第 3。

## 第一段：CUDA Core

**v0** 是经典的 shared memory 分块：每个块把 x 和 W 的一块读进 shared memory，16 × 16 个线程、每个线程算 2 × 2 个输出。虽然以前完整写过一次 FP32 矩阵乘，下标还是写错了两处；另外有一个精度问题：`__half` 相乘必须先转成 float 再乘，否则误差累积起来就超出容差。之后又做了三处小优化：scale 每组只乘一次；x 的 shared 数组每行 padding 到 34，W 的 shared 数组做了一次 swizzle，消掉 bank 冲突。从 27.9 ms 降到 16.0 ms，比朴素版的 255 ms 快了 10 多倍。

**v1** 把每个线程的输出扩到 8 × 8，用更通用的 XOR swizzle，并用 128 位的指令读 shared memory：9.72 ms，约 14.1 TFLOPS，已经是 FP32 CUDA Core 峰值的 72%。理论占用率只有 25%，但之后不管怎么调（沿 K 拆分、换块形状、提高占用率），都在 ±2% 以内。数量级的提升只能靠 Tensor Core。

## 第二段：Tensor Core

**这一版的代码骨架是大模型提供的，我主要是学习参考。** 这是 FP32 矩阵乘里没有的一章。

`mma.sync.m16n8k16` 是一条 warp 协作的指令：32 个线程一起完成一个 16 × 16 的 A 块乘 16 × 8 的 B 块，累加到 16 × 8 的 C 上，A 要行主序、B 要列主序；配套的 `ldmatrix` 一条指令把 8 × 8 的 FP16 小矩阵从 shared memory 读进 warp 里各线程的寄存器，正好是 mma 需要的布局：

```cpp
__device__ __forceinline__ void mma_16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
```

最关键的问题是 **scale 乘在哪里**。最直接的想法是先把权重反量化成 FP16，$(q - 8) \cdot s$，再交给 Tensor Core 去乘；但 FP16 只有 10 位尾数，$(q - 8) \cdot s$ 存进 FP16 会有舍入误差，4096 次乘加累积下来，性能测试里有几百个元素超出容差（实测 976 个）。正确的做法是：权重只存整数 q − 8，它在 FP16 里是精确的，Tensor Core 里的乘积也是精确的；每组的部分和在 FP32 里再乘 scale。

可是每组都要乘自己的 scale，难道要给每组开一套临时累加器？这里有个巧妙的办法：让累加器里存的不是 y，而是 $y / s_g$。设第 g 组的部分和是 $P_g$，累加器 $C$ 在处理完第 g 组时等于 $\left(\sum_{h \le g} s_h P_h\right) / s_g$。进入下一组之前乘一次比值：

$$
C \leftarrow C \cdot \frac{s_g}{s_{g+1}} + P_{g+1} = \frac{\sum_{h \le g+1} s_h P_h}{s_{g+1}}
$$

最后一组结束时乘 $s_{\text{last}}$，就得到 y。不用多开寄存器，思路和 online softmax 一模一样；前提是 scale 不为 0。

这也是用 `mma.sync` 而不用 WMMA 的原因：要按列乘 scale，就得知道每个累加器元素在哪一列。WMMA 没有规定 fragment 的布局，`mma.sync.m16n8k16` 规定了：每个线程固定持有每个 n8 块里第 2t 和 2t + 1 列（t = lane % 4）：

```cpp
// 一组结束：c 里是 y / s_g，乘上 s_g / s_{g+1}（最后一组乘 s_g）。
// n8 块的第 e 个元素在第 2t + (e % 2) 列。
const float s = __half2float(scales[n * groups + gi]);
const float r = gi + 1 < groups ? s / __half2float(scales[n * groups + gi + 1]) : s;
for (int mi = 0; mi < 4; ++mi) {
    c[mi][ni][e] *= r;
    c[mi][ni][e + 2] *= r;
}
```

shared memory 每行补 8 个 half，行距 80 字节，以 16 字节为单位是奇数，`ldmatrix` 读的 8 行正好落在 8 组不同的 bank 上，同时满足 16 字节对齐。块是 128 × 128，8 个 warp，每个 warp 算 64 × 32。本地 1.58 ms，比 v1 快了 6 倍；LeetGPU 上 1.97 ms、62.2 百分位。

## 第三段：流水线

**v4：`cp.async` double buffering。** A100 的 `cp.async` 可以把数据从全局内存直接搬进 shared memory，不经过寄存器，也不阻塞线程。x 和 scale 用 `cp.async` 预取下一个 K 分块；权重提前一个分块读进寄存器，算完当前分块之后再解码、写进下一个缓冲区。每个分块只同步一次，计算和访存互相掩盖。从 1.58 ms 降到 1.09–1.11 ms，快了 30%。不用 `cp.async` 只做 double buffering，效果不大，这也是 T4 和 A100 优化思路的差别：T4 上主要靠减寄存器、提高占用率，A100 上占用率的影响没那么大。

**v5：调大 warp tile。** 块改成 128 线程（2 × 2 个 warp），每个 warp 算 64 × 64：每个 k16 步用 8 次 `ldmatrix` 换 32 次 mma，而 v4 是 6 次换 16 次。1.04–1.05 ms。

**v6 和 v7：加深流水线。** 在 v4 上加 3 级 `cp.async` 流水线和 fragment double buffering，寄存器涨到 150 个，256 线程的块每个 SM 只放得下 1 个，反而慢了 23%（1.36 ms）。同样的改动加在 v5 上（v7，244 个寄存器，每个 SM 仍是 2 个块），只快了约 1%。规律是：多级流水线和 fragment double buffering，是在 warp 少的时候代替 warp 切换去掩盖延迟。v4 每个 SM 有 16 个 warp，加了只多占寄存器；v5 每个 SM 8 个 warp，加了才有用，但收益也被改写本身的开销抵掉了大半。

## 第四段：逐项拿掉，找瓶颈

租来的容器里用不了 Nsight Compute，只好用“逐项拿掉”的办法：每次去掉一部分工作（结果当然不对了），看耗时少多少。先确认负载下 GPU 一直是 1410 MHz、230 W，没有降频。

- **组边界换 scale 约占 18%。** 每组结束时要读两个 scale、做一次 IEEE 除法，还是一串依赖。**v8** 改成每个块开头用精确除法把所有比值算好，存成一张 16 KB 的 FP32 表；每组最后一个分块开始时，把这一组结束时要用的 16 个比值预取进寄存器。
- **解码也能省。** 原来每 4 个字节（8 个权重）要约 28 条指令。v8 用 FP16 的“魔数”技巧：0x6400 是 FP16 的 1024.0，把一个 nibble 按位或进尾数的低位，就得到 1024 + n，再减 1032 就是 n − 8；一条 `lop3` 同时处理相隔 16 位的两个 nibble，高 nibble 那一路用一条 `HFMA2` 乘 1/16 再减 72，最后用 `prmt` 把结果排成 k 的顺序。每 4 个字节降到 13 条指令：

```cpp
const uint32_t q8 = q >> 8;
uint32_t v0 = (q & 0x000F000F) | 0x64006400, v1 = (q & 0x00F000F0) | 0x64006400;
uint32_t v2 = (q8 & 0x000F000F) | 0x64006400, v3 = (q8 & 0x00F000F0) | 0x64006400;
const __half2 lo_off = __float2half2_rn(1032.f), hi_mul = __float2half2_rn(0.0625f), hi_off = __float2half2_rn(-72.f);
const __half2 p0 = __hsub2(*reinterpret_cast<__half2*>(&v0), lo_off);          // (n0, n4) - 8
const __half2 p1 = __hfma2(*reinterpret_cast<__half2*>(&v1), hi_mul, hi_off);  // (n1, n5) - 8
const __half2 p2 = __hsub2(*reinterpret_cast<__half2*>(&v2), lo_off);          // (n2, n6) - 8
const __half2 p3 = __hfma2(*reinterpret_cast<__half2*>(&v3), hi_mul, hi_off);  // (n3, n7) - 8
```

  比值表和新解码加在一起，v8 是 0.978–0.990 ms。

- **整条权重路径约占 25%**：全局读取、解码、写进 shared memory、再用 `ldmatrix` 读出来。单独去掉 A 或 B 的 `ldmatrix` 反而更慢，说明不是某一步特别慢。对策是让解码的结果被更多行复用：**v9** 把块改成 256 × 128（8 个 warp，4 × 2），每块解码好的权重被 256 行用，权重路径摊到每次乘加上的开销减半。248 个寄存器、96 KB shared memory，每个 SM 只放 1 个块，但还是快了：0.918–0.920 ms。
- **收尾约占 4%。** 块数是 GPU 同时能驻留的块数的 4.74 倍（v8 是 1,024 个块、每个 SM 放 2 个；v9 是 512 个块、每个 SM 放 1 个），最后一波只有约四分之三的 SM 有活干。可以把最后这一波沿 K 拆开（Stream-K / split-K），扣掉拆分本身的开销，只能省 2–3%，没做。

还试过两个没有收益的方向：

- **权重直接解码进寄存器**（Marlin 的做法），不经过 shared memory：M 方向的两个 warp 会各解一遍同一份权重，解码指令翻倍，实测慢 6–8%。Marlin 适合 decode 阶段的小 M（访存瓶颈），并且离线重排过权重；这道题 M = 4096，是计算瓶颈。
- **super grouping**（调整块的执行顺序来提高 L2 复用）：没有效果。A100 的 L2 有 40 MB，而这道题一共只读写约 72 MiB 数据，本来就没多少复用的空间。

## 小结

1. **先确认是计算瓶颈还是访存瓶颈。** 4096 的方阵是计算瓶颈，CUDA Core 做到 72% 就到头了，只能换 Tensor Core。
2. **精度决定 scale 乘在哪里。** 权重留成整数在 FP16 里精确，scale 乘在 FP32 累加器上；用 $s_g / s_{g+1}$ 逐组修正，就不用多开累加器。
3. **流水线不是越深越好。** 它的作用是在 warp 少的时候代替 warp 切换掩盖延迟；warp 多的时候只会多占寄存器。
4. **没有 profiler，就逐项拿掉。** 组边界占 18%、权重路径占 25%，对症下药各省了一截。
5. **计时前先让 GPU 升频。** 预热不够，Tensor Core 版本会慢 40%。

还没做的：decode 形状的 W4A16 GEMV，也就是 M = 1 到 16 的情况。那才是权重量化在推理里真正要加速的场景，瓶颈是访存，思路和这道题完全不同。

下一篇是前缀和（Prefix Sum），一路做到单趟的 decoupled look-back。
