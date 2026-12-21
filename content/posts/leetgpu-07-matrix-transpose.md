---
title: "LeetGPU CUDA 练习（7）：矩阵转置，padding 为什么是 2 而不是 1"
date: 2026-12-02T09:56:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507426054/"
  note: "本文补充了本地评测的数据和事后的分析。"
draft: false
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "shared memory"]
summary: "第一道二维的题，336 MB 的数据，又回到了带宽瓶颈。朴素版写入跨步，只到峰值带宽的 35%；用 shared memory 分块中转后读写都连续，到了 78%，快 2.2 倍。线程块是 16 宽、一个 warp 跨两行，所以 padding 要取 2；更大的 64×64 tile 反而变慢。"
---

{{< series-nav >}}

第七题是矩阵转置，系列里第一道二维的题。前面三题都是几百 KB 的小数据，瓶颈在同步；这题读写加起来 336 MB，又回到了第一篇向量加法那样的带宽瓶颈，考的是访存合并。做这题那两天 LeetGPU 不太稳定，所以下面以本地 A100 PCIe 40GB 的结果为准。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/matrix-transpose>。

## 题目和上限

签名是 `extern "C" void solve(const float* input, float* output, int rows, int cols)`：把 rows × cols 的矩阵转置成 cols × rows，两者都按行主序存储。正确的 kernel 结果应该逐位相同。功能测试最大到 8192 × 8192；性能测试是 7000 × 6000，读 168 MB、写 168 MB，一共 336 MB，是 L2（40 MB）的 8 倍多，所以 L2 热和 L2 冷的耗时几乎一样，下面只列一个。

按峰值带宽，本地这张卡（1,555 GB/s）最快约 0.22 ms，LeetGPU 的 A100 80GB 约 0.17 ms。

| 版本 | 做法 | 寄存器 / shared | 本地耗时 | 有效带宽 | LeetGPU |
|---|---|---|---|---|---|
| v0 | 朴素版：16 × 16 的块，每个线程搬一个元素 | 8 / 0 B | 0.6175 ms | 544 GB/s（35%） | |
| v1 | shared memory 中转：32 × 32 的 tile，16 × 16 的线程块，每个线程搬 2 × 2 个元素，tile 每行 padding 2 | 22 / 4352 B | 0.2785 ms | 1,206 GB/s（78%） | 0.24 ms，96.4 百分位 |
| 实验 | 64 × 64 的 tile，每个线程搬 4 × 4 个：变慢，没有采用 | 32 / 16896 B | 0.2918 ms | 1,151 GB/s（74%） | |

## v0：读是连续的，写是跨步的

```cpp
__global__ void matrix_transpose_kernel(const float* input, float* output, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.x + threadIdx.y;
    if (c < cols && r < rows) {
        output[c * rows + r] = input[r * cols + c];
    }
}
```

一个 warp 里相邻的线程 c 相邻，读 `input[r * cols + c]` 是连续的；但写 `output[c * rows + r]` 时，相邻线程的地址相差一整行（rows 个 float），一条写指令要碰很多个不同的 32 字节扇区，每个扇区只写几个字节。结果只到 544 GB/s，峰值的 35%。

块的形状对朴素版影响很大。做过一个对照：同样的朴素写法换成 32 × 8 的块，只有 168 GB/s（11%）。我的推测是：32 × 8 时一条 warp 写指令要碰 32 个不同的扇区，每个扇区只写 4 字节；16 × 16 时一个 warp 覆盖相邻的两行，每个扇区写 8 字节，只碰 16 个扇区，L2 要处理的事务少了一半。

## v1：用 shared memory 中转

经典做法：每个块负责一个 32 × 32 的 tile，先按行把 input 读进 shared memory，转置着存；`__syncthreads()` 之后，再按行从 shared memory 读出来，写到 output。这样读和写全局内存都是按行连续的，转置只发生在 shared memory 里：

```cpp
__shared__ float tile[TILE_XY][TILE_XY + 2];  // padding to reduce bank conflicts.
// ……
for (int i = 0; i < STRIDE_XY; ++i) {
    for (int j = 0; j < STRIDE_XY; ++j) {
        auto c = threadIdx.x + j * THREADS_XY;
        auto r = threadIdx.y + i * THREADS_XY;
        tile[c][r] = input[(row_block_start + r) * cols + (col_block_start + c)];
    }
}
__syncthreads();
for (int i = 0; i < STRIDE_XY; ++i) {
    for (int j = 0; j < STRIDE_XY; ++j) {
        auto c = threadIdx.x + j * THREADS_XY;
        auto r = threadIdx.y + i * THREADS_XY;
        output[(col_block_start + r) * rows + (row_block_start + c)] = tile[r][c];
    }
}
```

线程块是 16 × 16，每个线程搬 2 × 2 个元素；矩阵边缘不足一个 tile 的块走单独的分支，按实际剩下的行列数搬。结果 0.2785 ms，1,206 GB/s，峰值的 78%，比朴素版快 2.2 倍；LeetGPU 上是 0.24 ms、96.4 百分位。

## padding 为什么是 2

shared memory 分 32 个 bank，每个 bank 4 字节宽；同一个 warp 里如果有两个线程访问同一个 bank 的不同地址，就要分两次完成，这就是 bank 冲突。转置时写 shared memory 是按列写的，不加 padding 的话，一列里的元素全落在同一个 bank 上。

教科书的写法是 `tile[32][33]`，每行多一个元素，前提是一个 warp 正好是 tile 的一行，也就是 32 个线程。但我的线程块是 16 宽，一个 warp 跨 tile 的两行（threadIdx.y 相邻的两个值）。按列写入 `tile[c][r]` 时，地址是 34c + r，落在 bank (2c + r) mod 32 上：

- r 那一行的 16 个线程，c 从 0 到 15，正好占满和 r 奇偶性相同的 16 个 bank；
- r + 1 那一行占满另一种奇偶性的 16 个 bank；
- 32 个线程互不冲突。

如果 padding 是 1，bank 是 (c + r) mod 32，两行分别占 r 到 r + 15 和 r + 1 到 r + 16，重叠 15 个，就有 2 路冲突。所以 padding 要按 warp 的形状来定，不是固定加 1。

代价是按行读回时还有冲突（分析，没有实测）：读 `tile[r][c]` 的地址是 34r + c，同一个 warp 的两行分别落在 bank 2r 到 2r + 15 和 2r + 2 到 2r + 17 上，重叠 14 个，是 2 路冲突。线程块是 16 宽时，任何 padding 都没法让两个方向同时没有冲突；要两边都消掉，得改成 32 × 8 的线程块配 `tile[32][33]`（NVIDIA 官方博客的经典写法），或者用 XOR swizzle。我试过 XOR swizzle，效果差不多，就没有提交：瓶颈在显存带宽，这点 shared memory 冲突不是主要矛盾。

## 更大的 tile 反而变慢

把 tile 加到 64 × 64、每个线程搬 4 × 4 个元素，反而慢到 0.2918 ms。每个块要 16.5 KB 的 shared memory，寄存器从 22 个涨到 32 个，块数从约 4.1 万个降到约 1 万个。每个块的工作量大了，在 `__syncthreads()` 两侧等待的时间也更长，具体原因没有细查。

## 回头看代码时发现的一处

v0 计算行号时写的是 `blockIdx.y * blockDim.x + threadIdx.y`，应该是 `blockDim.y`。块是 16 × 16 的正方形，两者相等，所以碰巧没出错；换成 32 × 8 这样的长方形块，行号就算错了。

## 小结

1. **转置的关键是让全局内存的读和写都连续。** shared memory 中转之后，带宽从峰值的 35% 提到 78%。
2. **padding 要按 warp 覆盖的形状来定。** 一个 warp 跨两行时，padding 取 2 才能让按列写入没有冲突。
3. **带宽瓶颈下，shared memory 的 bank 冲突是次要的。** 读回时还有 2 路冲突，用 swizzle 消掉也没有变快。
4. **tile 不是越大越好。** 64 × 64 用了更多 shared memory 和寄存器，块数少了，反而变慢。

还没做的：先测天花板，用 `cudaMemcpy` 在显存内拷贝 168 MB，看这张卡上纯拷贝能到多少带宽，判断 78% 离上限还有多远。

下一篇是 INT4 Weight-Only Quantized MatMul，从 shared memory 分块一路做到 Tensor Core 和多级流水线，是这个系列最长的一题。
