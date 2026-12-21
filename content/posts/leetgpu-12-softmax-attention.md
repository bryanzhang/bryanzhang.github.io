---
title: "LeetGPU CUDA 练习（12）：手搓 Softmax Attention，从 0.15 ms 到 0.0413 ms"
date: 2026-12-15T14:01:19+08:00
migrated: 2026-12-21
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/508775056/"
  note: "本文补充了位置编码测试、各版本的共享内存用量，以及与 FlashAttention 2 的同机对照。"
draft: false
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "Attention", "Tensor Core"]
summary: "把 QKᵀ、softmax 和 PV 融合成一个 kernel，第一版却比朴素实现慢了 2.4 倍。一路改共享内存布局、4×4 寄存器分块和 K/V 双缓冲，FP32 的 v7 跑到 0.0435 ms，换上 TF32 的 v8 跑到 0.0413 ms，两次提交都拿到了当时的 A100 80GB CUDA 榜第一。"
---

{{< series-nav >}}

选 [Softmax Attention](https://leetgpu.com/challenges/softmax-attention) 这道题，我本来想自己写一遍 FlashAttention。做到最后，连分块的 online softmax 都没用上。

原因算一下就明白了。性能测试里，一个 Query 只看 256 个 Key。一个 block 算 8 行，把分数全存下来，也就 **8 × 256 × 4 = 8 KiB**。这 8 KiB 花得很值。算完所有分数，就再也用不到 K 了，原来放 K 的地方可以接着放 V。

我花时间最多的，恰好就是这几块共享内存。第一次把三个 kernel 合成一个，耗时从 99.3 µs 涨到了 235.5 µs。

## 题目里的两次矩阵乘

[参考实现](https://github.com/AlphaGPU/leetgpu-challenges/blob/main/challenges/medium/6_softmax_attention/challenge.py) 的计算可以写成三行。

```python
S = Q @ K.T / math.sqrt(d)
P = torch.softmax(S, dim=1)
O = P @ V
```

M = 512，N = 256，d = 128。512 个 Query 共用 256 对 Key 和 Value，每个向量 128 维。每行 softmax 都覆盖全部 256 列，没有因果掩码。单请求逐 token 解码时，一个头通常只有一个新 Query，那时 M = 1，和这里的并行度差很多。

两次矩阵乘合计约 6,711 万次浮点运算。Q、K、V 各读一遍，O 写一遍，共 768 KiB。中间的 S 有 512 × 256 个 float，单独一份就是 512 KiB。如果三步分开算，第一步写 S，第二步读 S 写 P，第三步再读 P，光这四次访问就有 2 MiB。这里算的是全局内存的读写量，哪几次能在 L2 命中，还得另算。

## v0 和 v1　先给手写版找两个参照

我先用 cuBLAS 做两次 SGEMM，中间插一个自己写的 softmax。看了下各个 kernel 的时间，softmax 居然占了不小一块。256 列正好一个 warp 每个 lane 分 8 个数，我就读两次 `float4`，把它们留在寄存器里，算完行最大值和归一化分母，直接用这 8 个数写结果。整个调用从 32.8 µs 降到 29.7 µs。

另一个参照是 FlashAttention 2。题目给的是 FP32，我在入口把 Q、K、V 转成 FP16，调用库里的前向和合并 kernel，再把输出转回 FP32，测到 24.6 µs。后面我又把这两次类型转换单独拿出来看了一下。

题目不允许用外部库，这两个版本都只在本地跑。能提交的 [v1](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v1.cu) 把两次 SGEMM 换成了最朴素的写法，一个线程算输出矩阵的一个元素，保留中间的 softmax。LeetGPU 上跑了 0.15 ms。

## v2　为什么合起来慢了 2.4 倍

最初想把两次矩阵乘接起来时，我卡在了分块上。假设一个 block 只负责 O 的 16 行、16 列，为了算这 16 列，我得先算出对应的 16 行 P。隔壁 block 算接下来的 16 列，还是要用这 16 行 P。这样把 128 列切成 8 份，QKᵀ 和 softmax 也跟着算了 8 遍。

我的做法是让一个 block 包下这 16 行的**全部输出列**。先分批搬 K，算出 16 × 256 的分数，逐行做 softmax。再分批搬 V，每次算 16 个输出列，8 次共用同一份 P。这和 [Apex FMHA 处理短序列的思路](https://arxiv.org/pdf/2205.14135#page=27) 相近。

这样每个 block 里有 8 KiB 的 Q、8 KiB 的 K 分块、16 KiB 的 V 分块和 16 KiB 的分数，合计 48 KiB。[v2](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v2.cu) 把中间结果留在了片上，结果却比 v1 慢了约 2.4 倍。下一步得看这 48 KiB 是怎么读写的。

### 先让错位的结果能看懂

调试时全是随机数，某个元素差了 0.003，很难看出是读错了一行，还是转置时串了一列。我给[本地评测程序](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/harness/harness.cu)加了一个 `position` 用例，尺寸和性能测试完全一样。

先让 `V[j,c] = 1024*j + c`。一行权重之和是 1，所以加权结果里，列号 c 会原样留下来。接着把 Key 的 8 位行号编码到 128 维里，每 16 维表示一位。设计 Q 和 K，让某一位匹配时的 softmax 权重恰好是失配时的 R 倍。前 256 个 Query 用 R = 3，后 256 个用 R = 7。

每一位翻转的概率就是 `p = 1/(1+R)`。于是 Key 行号的加权平均值是 `255*p + (1-2*p)*(i%256)`。代回 V，输出可以直接心算。

```text
i < 256     O[i,c] = 65280 + 512*i       + c
i >= 256    O[i,c] = 32640 + 768*(i-256) + c
```

比如 `O[17,31]` 应该是 74015。要是读成了 74016，我会先查第 31、32 列之间的分块边界。这个量级上，用题目的相对误差门限，差 1 也能通过。调试用例要求误差小于 0.5，错一列就能抓到。

## v3　奇数行翻转一个 bit

K 和转置后的 V 有个共同的问题。相邻线程读不同行的同一列，行跨度又正好是 32 个 float 的整数倍，于是不同地址挤在同一组 bank 上。[v3](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v3.cu) 对它们分别做了 XOR 重排。以 K 为例，把每行按 `float4` 编号，逻辑上第 g 组放到第 `g ^ (row & 31)` 组。写和读都用同一个映射，四个 float 仍然挨在一起。

有一处两路冲突藏得更深。线程块是 16 × 16，写分数矩阵时，一个 warp 的前 16 个 lane 写偶数行，后 16 个 lane 写下一行。两行相距 256 个 float，所以两组线程都落在同样的 16 个 bank 上。我给奇数行的列号翻转了第 4 位。

```cpp
smsub[r][c ^ ((r & 1) << 4)] = sum * scale;
```

举个例子，写第 0 到 15 列时，偶数行照旧，奇数行写到第 16 到 31 列，恰好把 32 个 bank 用完。中间做 softmax 时甚至不用把顺序调回来。整行的数换了位置，最大值和数学上的分母都一样。到了 PV，P 的列号要和 V 的行号对上，这里才需要按原来的映射读。

大头改完，235.5 µs 降到了 68.6 µs。再把剩下两处两路冲突处理掉，测到 67.6 µs，只差了 1 µs。

## v4 和 v5　两块 K 正好占一块 V 的地方

v4 先把 `ksub` 和 `vsub` 合成一块。QKᵀ 算完，等整个 block 都读完 K，就可以覆盖它。这样每块从 48 KiB 降到 40 KiB。我还试过把两次乘法内层循环的 unroll 去掉，寄存器用量少了一半多，占用率提高了，实测却略慢了一点。

v5 以后的几个版本，我后来又自己动手写了一遍。有个细节，光看“双缓冲”三个字很容易漏掉。**留给 V 的 16 KiB，刚好能放两个 8 KiB 的 K 分块。** 只要 K、V 分阶段用这块内存，就可以给 K 加双缓冲，整个 block 仍然只用 40 KiB。

[v5](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v5.cu) 用 `cp.async` 搬 Q 和第一块 K。等当前块到齐，先发出下一块 K 的拷贝，再开始计算当前块。到了 V 这一段，旧代码每 16 个线程里只有 4 个去读 `float4`。我把线程编号拉成一维，每 4 个相邻线程合读一行的 16 列，整个 warp 都有事做。这个版本本地 53.2 µs。

## v6　每个线程算 4 × 4 个结果

这一版的收益最出乎我意料。之前花了不少时间想怎么把数据从显存搬进来，仔细看内层循环，搬进来以后，线程还得反复从 shared memory 读它们。

拿 PV 举例。固定归约维上的一个位置，左边取 4 行 P 的 4 个数，右边取一行 V 的连续 4 个数，做一次外积。

```cpp
// 只画出归约维上的一步。acc 的 16 个累加量留在寄存器里。
#pragma unroll
for (int i = 0; i < 4; ++i) {
    acc[i].x += a[i] * b.x;
    acc[i].y += a[i] * b.y;
    acc[i].z += a[i] * b.z;
    acc[i].w += a[i] * b.w;
}
```

如果 16 个结果各自算，每一步按标量数要读 16 × 2 个操作数。现在只要 4 + 4 个，每个复用 4 次。这个账算的是线程需要的操作数，实际访存指令和 bank 事务还受向量化、广播影响。

[v6](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v6.cu) 里，一个 warp 的 32 个 lane 横着铺开，每个 lane 管连续 4 列，正好覆盖 128 列。每个 warp 算 4 行，4 个 warp 还是算 16 行。QKᵀ 的 256 列分两次算，PV 的 128 列一次算完。

这里我把 K 和 V 都改成了单缓冲。K 每次搬 128 × 32，V 每次搬 32 × 128，各占 16 KiB。除了寄存器分块，线程分工和数据布局也变了。整个版本实测从 53.2 µs 降到 32.8 µs，少了约 38%。

## v7　行数减半，K 和 V 都能双缓冲

v6 每块算 16 行，512 行只发 32 个 block。A100 有 108 个 SM，即使每个 block 都分到不同的 SM，同时也只能用上 32 个。把 `TILE_M` 降到 8，改用两个 warp，block 数就翻了一倍。

再算一遍每个 block 的共享内存，单位都是 KiB。分数和归一化后的 P 原地复用。

| 版本 | Q | 分数 / P | K、V 缓冲区 | 合计 |
|---|---:|---:|---|---:|
| v2、v3 | 8 | 16 | K 占 8，V 占 16 | 48 |
| v4 | 8 | 16 | 共用 16 | 40 |
| v5 | 8 | 16 | 两块 K 或一块 V，共 16 | 40 |
| v6 | 8 | 16 | 一块 K 或一块 V，共 16 | 40 |
| v7、v8 | 4 | 8 | 两块 K 或两块 V，共 32 | 44 |

从 v6 到 v7，Q 和 P 一共省下 12 KiB，再多用 4 KiB，就能多放一个 16 KiB 的缓冲区。**K 和 V 加双缓冲，总共只需要两个槽。**

还有一个可以提前发起拷贝的地方。最后一块 K 读完，大家同步一下，马上就能开始搬第一块 V。V 到了才用得上的是 PV，中间还有完整的 8 行 softmax 可以算。

```cpp
// 第一块 V 的拷贝和 softmax 重叠，省略了行列下标。
__syncthreads();
prefetch_v(kv[0], V, 0, tid);  // 里面做 cp.async 和 commit_group
softmax_in_place(p);

for (int s = 0; s < 8; ++s) {
    wait_copies();             // cp.async.wait_group 0
    __syncthreads();
    int stage = s & 1;
    if (s + 1 < 8) prefetch_v(kv[stage ^ 1], V, s + 1, tid);
    accumulate_pv(p, kv[stage], s);
}
```

这段是 [v7](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v7.cu) 的简化流程。两个等待各管一件事。[每个线程先等自己提交的拷贝完成](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-wait-group)，再让整个 block 会合。这样读当前槽时，别的线程负责搬的数据也已经到了。覆盖另一个槽时，也知道另一个 warp 不会再读它。

本地测到 23.6 µs。提交到 LeetGPU，A100 80GB 的 CUDA 榜上显示 0.0435 ms，第一次排到了第一名。这时两次乘法还都用的 FP32 CUDA Core。

## v8　只换乘法，看看 Tensor Core 能省多少

这次特意保留了 v7 的分块、两个 warp 的分工和 K/V 流水线。把两次乘法改用 [TF32 的 MMA 指令](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)，累加仍用 FP32。

```ptx
mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
```

麻烦在于，原来一个 warp 算 4 行 × 128 列，指令算的是 16 × 8。我的做法是把乘法倒过来看。算 QKᵀ 时先算 KQᵀ，算 PV 时先算 VᵀPᵀ，把 128 个输出位置放在 MMA 的 16 行这一侧。另一侧只有 4 个 Query，填不满 8 列，就把这 4 列重复一次，算完只取需要的结果，再用 warp shuffle 拼回每个 lane 的 4 × 4。

这么做是为了保留 v7 的分工，也付出了重复计算和重排的代价。我试过拆出残差、用 3 次或 4 次 TF32 乘法补偿精度。按这套分块，只有直接用一次 TF32 的版本更快。最后仓库只留了 [v8_1xtf32.cu](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/solutions/v8_1xtf32.cu)。

每线程寄存器从 168 个涨到 199 个。榜单成绩从 0.0435 ms 降到 **0.0413 ms**，耗时再降 5.1%，当时仍排第一。

## 把各版成绩放在一起

本地一列取 12 月 15 日到 19 日每次记录里清空 L2 后的单次调用中位数。中途换过机器。右边一列是提交卡片或当时排行榜上的已验证计时。两列分开看，空缺的地方没有单独记录。

| 版本 | 主要改动 | 本地 L2 冷 | LeetGPU A100 80GB |
|---|---|---:|---|
| v0 | cuBLAS，优化独立的 softmax | 32.8 → 29.7 µs | 仅本地 |
| v0 | FlashAttention 2，含类型转换 | 24.6 µs | 仅本地 |
| v1 | 朴素矩阵乘，三个 kernel | 99.3 µs | 0.15 ms，60.1 百分位 |
| v2 | 整行融合 | 235.5 µs | — |
| v3 | 共享内存 XOR 重排 | 68.6 → 67.6 µs | 0.10 ms，81.7 百分位 |
| v4 | K 和 V 共用缓冲区 | — | — |
| v5 | K 双缓冲，V 全 warp 加载 | 53.2 µs | 0.08 ms，91.8 百分位 |
| v6 | 4 × 4 寄存器分块 | 32.8 µs | 0.07 ms，96.0 百分位 |
| v7 | 每块 8 行，K 和 V 都用双缓冲 | 23.6 µs | 0.0435 ms，第 1 名 |
| v8 | 1× TF32 | 22.5 µs | 0.0413 ms，第 1 名 |

## 和 FlashAttention 还差多少

只看上表，很容易觉得 v7 已经和 FlashAttention 差不多快了。我后来把它们放到同一张 A100 PCIe 40GB 上，特意加了一组输入已经是 FP16、输出也保留 FP16 的测试。

[对照程序](https://github.com/bryanzhang/leetgpu-cuda/blob/main/softmax-attention/harness/compare_flash.cu)用同一组输入，预热后交错测 7 轮，每轮 24 组，每组连续调用 96 次。先取各轮的每次耗时中位数，再取 7 轮的中位数。误差以 CPU 双精度计算后转成 FP32 的结果为准。

| 实现 | 每次耗时 | 最大绝对误差 |
|---|---:|---:|
| v7，FP32 | 19.37 µs | 1.02 × 10⁻⁸ |
| v8，TF32 乘法、FP32 累加 | 17.92 µs | 4.53 × 10⁻⁶ |
| FlashAttention 2，含 FP32 输入输出转换 | 20.18 µs | 6.13 × 10⁻⁶ |
| FlashAttention 2，原生 FP16 | **13.87 µs** | 6.13 × 10⁻⁶ |

同一套 [FlashAttention 2.8.3.post2](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2) 前向和合并 kernel，算上把 Q、K、V 转成 FP16、再把输出转回 FP32 的开销，合计多了 6.31 µs。这 6.31 µs 足够改变排名。上游如果已经给了 FP16，原生版本在这组测试里最快。

精度也得连着输入一起看。性能用例的输入均匀分布在 [−0.1, 0.1]，绝对和相对容差都是 1e-4。v8 的专用路径只处理 512 × 256 × 128 且指针按 16 字节对齐的输入，另外四个基础用例走的是通用路径。再看前面的 `position` 测试，V 最大到 261247，转成 FP16 时就已经溢出了。

## 这次先停在 256 个 Key

如果把 N 从 256 改成 4096，光是 8 行分数就要 128 KiB，原来只用 8 KiB。那时就值得沿着 Key 这一维切块，一边合并各块的最大值和指数和，一边按新的归一化基准修正已经累加的输出。这是我想留给下一道长序列题的 [FlashAttention](https://arxiv.org/abs/2205.14135) 练习。

这次最让我长记性的还是 v2。省了中间矩阵的全局读写，反倒慢了 2.4 倍。后来我每次改分块，都会在纸上把两个问题算一遍。一个线程从共享内存取到一个数，能拿它做几次乘加？最后一个用到这块内存的 warp，什么时候读完？

[各版源码和本地评测脚本](https://github.com/bryanzhang/leetgpu-cuda/tree/main/softmax-attention)都在这里。复测可以从下面几条命令开始。

```bash
cd softmax-attention
./submit.sh solutions/v2.cu position
./submit.sh solutions/v7.cu
./submit.sh solutions/v8_1xtf32.cu
./compare-flash.sh
```
