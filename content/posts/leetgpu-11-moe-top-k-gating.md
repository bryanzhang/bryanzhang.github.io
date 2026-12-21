---
title: "LeetGPU CUDA 练习（11）：MoE Top-K Gating，用一个 warp 从 64 个专家里选两个"
date: 2026-12-10T22:51:30+08:00
migrated: 2026-12-21
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/508360530/"
  note: "本文补充了本地计时、寄存器对照实验和对 v2 的代码复查。"
draft: false
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "MoE", "Top-K"]
summary: "每个 token 从 64 个专家里选两个。把理论占用率从 62.5% 提到 100%，kernel 仍要 8.4 µs。把 k 固定为 2，再让一个 warp 处理一行，kernel 最快跑到 5.2 µs，LeetGPU 提交时排进了前三。"
---

{{< series-nav >}}

写完 [MoE Top-K Gating](https://leetgpu.com/challenges/moe-top-k-gating) 的第一版，我盯上了评测报告里的两个数。每个线程用 41 个寄存器，SM 理论占用率只有 62.5%。把寄存器压到 29 个，占用率提到 100%，再一看时间，还是 8.4 µs 左右。

回头看代码，倒是有个更显眼的数。**一行只有 64 个数，我派了 256 个线程去读。** 一个 block 里有 8 个 warp，后面 6 个根本没读输入，拿着我填的 `-FLT_MAX`，还得参加后面的规约和同步。

## 从 64 个专家里选两个

这道题给一个 M × E 的 FP32 矩阵。每行对应一个 token，每列对应一个专家，矩阵里的数是路由器给专家打的分。按[题目的参考实现](https://github.com/AlphaGPU/leetgpu-challenges/blob/main/challenges/medium/67_moe_topk_gating/challenge.py)，每行要按分数从高到低输出 k 个专家的下标，再对**选中的 k 个分数**做 softmax，得到对应的权重。

比如把一行分成两半，只列出每半行里得分最高的两个专家，下标从 0 开始。

| 专家范围 | 第一名 | 第二名 |
|---|---|---|
| 0 到 31 | 3 号，9 分 | 21 号，8 分 |
| 32 到 63 | 34 号，7 分 | 57 号，6 分 |

这一行应该输出 `[3, 21]`。减去最高分 9，对 `[0, -1]` 做 softmax，权重约为 `[0.7311, 0.2689]`。如果两半各出一个第一名，21 号就被漏掉了。

这也是后面几个版本都用到的性质。**要选全局前两名，每组保留前两名就够了。** 组内排第三的，光在自己组里就有两个排在它前面。

性能测试是 M = 1,024、E = 64、k = 2。读入 256 KiB 的 logits，写出各 8 KiB 的下标和权重。按本地 A100 40GB 的峰值带宽 1,555 GB/s 算，搬这 272 KiB 只要约 0.18 µs。实际跑起来，光 kernel 就花了好几微秒。

## v0　一个 block 处理一行

题目允许 E 最大到 256，k 最大到 E。[v0](https://github.com/bryanzhang/leetgpu-cuda/blob/main/moe-top-k-gating/solutions/v0.cu) 就用了 256 个线程，每个线程拿一个分数。每个 warp 先选出自己的前 `min(k, 32)` 名，存到 shared memory，再在 block 内合并。

### 最大值是哪个 lane 的

规约只能拿到分数，题目还要专家下标。我的做法是先把 float 的位表示转成保序的有符号整数，用 `__reduce_max_sync` 找出最大值，再让所有分数等于最大值的 lane 投票，取掩码中最低的那个置位。

```cpp
__device__ int float_to_ordered_int(float x) {
    int i = __float_as_int(x);
    return i ^ ((i >> 31) & 0x7fffffff);
}

__device__ void warp_reduce_max_and_lane(float x, float& best, int& winner) {
    int m = __reduce_max_sync(0xffffffff, float_to_ordered_int(x));
    best = __int_as_float(m ^ ((m >> 31) & 0x7fffffff));
    unsigned mask = __ballot_sync(0xffffffff, x == best);
    winner = __ffs(mask) - 1;
}
```

正数的位模式不动，负数保留符号位，把其余 31 位翻转。这样一来，负数之间的顺序也对了。选中一个 lane 后，下一轮把它的分数替换成 `-FLT_MAX`，再做一次就拿到了第二名。

最初这里用过 `__match_any_sync`，参数传的是 `x == best`。假设只有 lane 3 拿到最大值，lane 3 得到的掩码只有第 3 位为 1，其余 31 个 lane 得到的掩码却有 31 位为 1。两组各自用 `__ffs` 选组长，连 lane 0 也当选了。换成 `__ballot_sync`，所有 lane 才都拿到同一张选票。

### 拿走第一名，谁来补位

我把各个 warp 的第一名放在同一列，第二名放在下一列，代码里管一列叫一个 channel。每列先把最大的数换到列首。

还用上面的例子。第一列是 9 和 7，第二列是 8 和 6。取走第一列的 9 以后，把第二列的 8 补到 9 的位置，再让它跟留下来的 7 比，第二名就是 8。如果 7 换成 8.5，第二名就会来自另一个 warp。分数和专家下标得一起移动。

补位这几行代码让我调了好一阵。各个 lane 先读右边一列，再覆盖自己这一列。读和写之间要等一下，免得左边还没读，右边就把数改了。我把默认掩码的 `__syncwarp()` 写进了只有部分 lane 会走的分支，程序就卡住了。后来让整个 warp 先读完、同步，再由需要写的 lane 去写。softmax 的分母也得放在 shared memory 里，线程 0 累加完，负责写各个权重的线程都得读到它。

## v1　把 k 固定为 2

去掉那 12 个寄存器为什么没快？我在同一张卡上给 v0 做了几组对照，下面是当时记下来的 kernel 时间。

| 改动 | 寄存器 / 线程 | 每个 SM 最多驻留的 block 数 | kernel |
|---|---:|---:|---:|
| 原版，编译时加 `-rdc=true` | 41 | 5 | 8.1–9.2 µs |
| 除法换成 `__fdividef` | 41 | 5 | 9.2 µs |
| 加 `__launch_bounds__(256, 6)` 或 `(256, 8)` | 29 | 8 | 8.4–8.8 µs |
| 去掉 `-rdc=true` | 31 | 8 | 8.4 µs |
| 编译期固定 k = 2 | 28 | 8 | 6.5–7.3 µs |

每个 block 有 8 个 warp。一个 SM 最多驻留 5 个 block 时，理论占用率是 40 / 64 = 62.5%。加上 `__launch_bounds__` 后能驻留 8 个 block，也没有发生寄存器溢出。

但这张 A100 有 108 个 SM。按最多同时驻留的 block 数算，原来一次能放下 540 个，后来能放下 864 个。总共 1,024 个 block，两种配置都放不完。更关键的是，每行依旧要先选 warp 内的前两名，再跨 warp 合并、补位、再合并。提高驻留上限没有省掉其中任何一步。

最后一组用的就是 [v1](https://github.com/bryanzhang/leetgpu-cuda/blob/main/moe-top-k-gating/solutions/v1.cu) 的思路。让编译器提前知道 k = 2，channel 数、部分 shared memory 偏移和循环次数都能在编译期算出来。v1 还去掉了 `s_topk_indices`，每选出一个专家，线程 0 直接把下标写到输出。这个版本用了 30 个寄存器，kernel 跑到 6.8 µs。

## v2　一个 warp 处理一行

既然 64 个数分成两组，每组只需要留两个，那就让同一个 warp 连做两次。

1. 32 个 lane 读第 0 到 31 列，选两次最大值，留下两个候选。
2. 同样的 32 个 lane 再读第 32 到 63 列，留下另外两个候选。
3. 前 4 个 lane 各拿一个候选，其他 lane 填 `-FLT_MAX`。整个 warp 再选两次，lane 0 写回下标和归一化后的权重。

单看一行，两个半行从并行变成了串行。但用一个 warp 就能做完，也就省掉了跨 warp 的合并和块级同步。一个 block 仍然是 256 个线程，现在能各自独立地算 8 行。

| 版本 | block 数 | 理论占用率 | 本地 kernel | 本地 `solve()`，L2 冷 | LeetGPU 提交结果 |
|---|---:|---:|---:|---:|---|
| v0 | 1,024 | 62.5% | 8.4 µs | 13.3 µs | 0.04 ms，第 17.6 百分位 |
| v1 | 1,024 | 100% | 6.8 µs | 13.3 µs | 0.02 ms，第 89.5 百分位 |
| v2 | 128 | 100% | 5.2 µs | 11.3 µs | 0.02 ms，第 92.1 百分位 |

表里取的是原日志截图里的三次测量。v2 在本地改过几次，表中是较早一次的 5.2 µs，后来去掉专用版本启动时多申请的 148 B 动态共享内存，另一次测到 5.4 µs。

本地用 A100 PCIe 40GB，kernel 时间来自 L2 热时的 CUPTI 跟踪，`solve()` 一列是每次清空 L2 后用 CUDA event 测 20 次的中位数。两列的缓存条件不同，不能直接相减来算发射开销。LeetGPU 用的是 A100 80GB，提交页上 v1、v2 都显示 0.02 ms，v2 当时进了排行榜前三。

我觉得最有意思的是最后一行的两个数字。理论占用率 100%，但全卡最多可以同时驻留 864 个这样的 block，实际只发了 128 个，只占 14.8% 的位置。前一个数回答的是一个 SM 最多能放多少个 warp，后一个数看的是这次总共发了多少活。**这次发的活最少，反而最快。**

## 回头看代码

当时还想试一行用两个 warp，各读 32 个数，用 barrier 同步后再合并。这样能把两次局部选择并起来，代价是两个 warp 又得互相等。这个版本还没测。

这次整理文章，回头看[仓库里固定了 PERF_E 的 v2](https://github.com/bryanzhang/leetgpu-cuda/blob/0a75e470c9854b9437452bd31c1880e53c191829/moe-top-k-gating/solutions/v2.cu)，还有两处值得补上。

第一处是输入边界。入口允许 `M == 1024 && k == 2 && E <= 64` 走专用版本，里面却按固定的 64 列读取。取 E = 32，第一行最高两分为 9 和 8，第二行第一个分数为 10，第一行就会选出一个根本不存在的 32 号专家。到了最后一行，还会读出输入数组的末尾。最简单的改法是把入口收紧到 `E == 64`，其他形状交给通用版本。上表的性能测试正好是 64 列，碰不到这个问题。

第二处是 warp 内的数据交接。lane 0 把四个候选写进 shared memory，接下来由前四个 lane 分别读取。这里虽然省掉了 `__syncthreads()`，但按 [CUDA 的同步规则](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#synchronization-functions)，写完、读之前还应该让整个 warp 执行一次 `__syncwarp()`。上面的数字是当时的实测，没包括这两处修改。

完整代码和本地评测脚本在 [leetgpu-cuda/moe-top-k-gating](https://github.com/bryanzhang/leetgpu-cuda/tree/main/moe-top-k-gating)。
