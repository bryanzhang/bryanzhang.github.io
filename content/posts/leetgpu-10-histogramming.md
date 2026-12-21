---
title: "LeetGPU CUDA 练习（10）：直方图，私有化和向量化，以及一次没用的 warp 聚合"
date: 2026-12-06T12:57:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507878180/"
  note: "本文补充了本地评测的数据、不同输入分布的对比和事后的复查。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "直方图", "原子操作"]
summary: "5000 万个 int 统计 256 个 bin，读 200 MB，是访存瓶颈。shared memory 私有化比全局原子加快 17 倍；int4 读取加每线程多读几个，再快 5.8 倍，kernel 到了峰值带宽的 90%。每线程私有直方图慢 9 倍，__match_any_sync 在 warp 内先合并相同的值慢 4.9 倍，偏斜输入下也没赢。LeetGPU 0.18 ms、90.5 百分位。"
---

{{< series-nav >}}

第十题是 Histogramming，前十题的最后一篇。和前面几道小规模的题不同，这题的性能测试要读 200 MB，瓶颈终于落在了带宽上。前后 4 个版本，两个有用、两个没用，没用的那两个反而学到的更多。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/histogramming>。

## 题目和上限

签名是 `extern "C" void solve(const int* input, int* histogram, int N, int num_bins)`：统计 int32 数组里 [0, num_bins) 每个值出现的次数。N 最大 1 亿，num_bins 最大 1024。按 `torch.allclose`（1e-5）判定；性能测试每个 bin 约 19.5 万次，允许的误差接近 2，差 1 也算对，不过正确的实现本来就该一个不差。

性能测试 N = 5000 万、256 个 bin、均匀分布。只读 200 MB，按本地 A100 40GB 的峰值带宽 1,555 GB/s 算约 129 µs，是访存瓶颈，不是发射瓶颈。还有一个细节：示例测试里的 `histogram` 是用 `torch.empty` 分配的，`solve()` 必须自己把每个 bin 都写一遍，不能假设它从 0 开始。

| 版本 | 做法 | 本地（L2 冷） | LeetGPU |
|---|---|---|---|
| 朴素版 | 每个元素一次全局原子加（对照） | 16.35 ms | — |
| v0 | shared memory 私有化，单 kernel 块间合并 | 0.967 ms | 0.68 ms，51.1 百分位 |
| v1 | 每线程一份私有直方图 + warp 规约 | 8.38 ms | — |
| v2 初版 | v0 加 `int4` 读取，每线程连续读 1 / 4 个 `int4` | 0.289 / 0.167 ms | 0.38 ms，57.2 / 0.18 ms，90.5 |
| v2 | 改成跨步读取 | 0.165 ms | 未提交 |
| v3 | v2 加 `__match_any_sync` 在 warp 内合并相同的值 | 0.691 ms（A100 SXM 80GB） | 0.71 ms，48.8 |

## v0：shared memory 私有化

最直接的写法是每个元素对全局的 `histogram` 做一次 `atomicAdd`，5000 万次原子加挤在 256 个地址上，本地 16.35 ms。

v0 让每个块先在 shared memory 里开一份自己的直方图（私有化），一个线程一个元素，对 shared memory 做原子加；块内统计完，再把 256 个 bin 合并到全局。shared memory 的原子加很便宜，全局的原子操作也从每个元素一次，变成了每个块每个 bin 两次（下面会讲），本地 0.967 ms，快了 17 倍。豆瓣原文里的感慨是“看来 shared memory 原子变量性能还行”。

块间合并没有用第二个 kernel，而是借了 Softmax、RMSNorm 里“最后一个块收尾”的思路，只是按 bin 来做：每个 bin 有一个全局累加值和一个计数器，每个块把自己这个 bin 的计数加到累加值上，再给计数器加一，看到自己是最后一个的块就把结果写进 `histogram`，顺便把累加值和计数器清零，留给下一次调用：

```cpp
__inline__ __device__ void update_histogram(int idx, unsigned int s_bin, int* histogram) {
    device_atomic(g_histogram[idx]).fetch_add(s_bin, cuda::memory_order_release);
    if (atomicAdd(&g_done_blocks[idx], 1) == gridDim.x - 1) {  // the last block
        histogram[idx] = g_histogram[idx];
        g_done_blocks[idx] = 0;
        g_histogram[idx] = 0;
    }
}
```

这样单个 kernel 就做完了，也不用 `memset`：每个 bin 最后都会被写一次，计数为 0 的 bin 写的就是 0，正好满足 `torch.empty` 的要求。这段代码的内存序其实写得不对，放到后面“回头看代码”里说。

v0 每块 1024 个线程、一个线程一个元素，共 48,829 个块。LeetGPU 上 0.68 ms，51.1 百分位。

## v1：每线程一份私有直方图，慢了 9 倍

v1 想把原子操作彻底去掉：每个线程处理 64 个元素，在自己的私有数组里计数，再对 256 个 bin 逐个做 warp shuffle 规约。结果是 8.38 ms，比 v0 慢 9 倍。豆瓣上当时的猜测是“每个线程都要把每个 value 去遍历”，事后看主要有两个原因：

- **私有数组只能放在 local memory。** 数组下标取决于输入的数据，编译期不知道，寄存器没法按下标寻址，256 个 int 的数组就放进了 local memory（1 KB 的栈），每次计数都是一次 local memory 的读改写，比寄存器慢得多。
- **规约的工作量比读数据还大。** 每个块要对 256 个 bin 各做一轮 shuffle 规约，而每个线程只读了 64 个数，算得比读得还多。

另外两个小插曲：256 次的循环加了 `#pragma unroll`，ptxas 编译了 40 秒，去掉后 3 秒；初版在同一个 kernel 里跨块合并，却没有任何全网格的同步手段，性能测试 256 个 bin 全错。后者和 v0 的教训是同一个：同一个 kernel 里跨块合并，必须有原子加或“最后完成的块”这样的同步手段。

## v2：int4 读取，每线程多读几个

回到 v0，用 `int4` 一次读 4 个数。每个线程读 1 个 `int4` 时本地 0.289 ms，LeetGPU 0.38 ms，豆瓣原文记的是“分位线提升不明显”（57.2）；每个线程连续读 4 个 `int4` 时本地 0.167 ms，块数降到 3,052 个，LeetGPU 0.18 ms，90.5 百分位，这是这道题在 LeetGPU 上的最好成绩。

从 0.967 ms 到 0.167 ms 快了 5.8 倍，有两方面的原因：一是每条读指令读 16 字节、每个线程读 64 字节，访存请求少了；二是块少了，每个块合并到全局的那 256 × 2 次原子操作的总数也少了。顺手扫了一下块数：1,526 块 0.168 ms、763 块 0.182、382 块 0.205、191 块 0.290，6,104 块反而是 0.185 ms。

之后把读取方式改成跨步：线程 t 读第 t、t + T、t + 2T、t + 3T 个 `int4`（T 是总线程数），相邻线程读相邻的 16 字节：

```cpp
const int total_threads = blockDim.x * gridDim.x;
const int n4 = N / 4;
#pragma unroll
for (int i = 0; i < N_INT4; ++i) {
    const int k = tid + i * total_threads;
    if (k < n4) [[likely]] {
        int4 value = reinterpret_cast<const int4*>(input)[k];
        atomicAdd(&s_bins[value.x], 1);
        atomicAdd(&s_bins[value.y], 1);
        atomicAdd(&s_bins[value.z], 1);
        atomicAdd(&s_bins[value.w], 1);
    }
}
if (tid < N % 4) [[unlikely]] {
    atomicAdd(&s_bins[input[4 * n4 + tid]], 1);
}
```

速度和连续读几乎一样（0.165 对 0.167 ms），好处是对块数不敏感：96 到 3,052 个块都在 0.165–0.168 ms 之间，48 个块时才掉到 0.214 ms。kernel 本身 0.143 ms，读 200 MB 约 1,400 GB/s，是峰值带宽的 90%，和同型号机器上测的 memcpy（约 1,360 GB/s）相当，这道题在带宽上已经没什么空间了。L2 冷的计时比 kernel 多出约 20 µs，我推测和清空 L2 的那次 `memset` 留下的脏数据在 kernel 运行时写回有关，没有验证。这一版没有再提交到 LeetGPU。

改成跨步读取的过程中出过一次错：中间一版的边界判断还是按“每个线程连续 16 个元素”来算的，末尾跨界的 `int4` 也整块读进来了，越界读到的值被计进了直方图，5 个功能测试全错。本地评测在输入前后放了合法的 bin 编号作为保护区，越界读一定会被计数，再用 `./debug.sh` 跑 compute-sanitizer 定位到行。改成每个 `int4` 按自己的下标判断（`k < n4`），最后 N % 4 个元素单独处理，就对了。

## v3：warp 内先合并相同的值，慢了 4.9 倍

直方图常见的一个优化是：如果同一个 warp 里有多个线程要加同一个 bin，先在 warp 内合并，再由一个线程加总数，减少原子操作的冲突。v3 用 `__match_any_sync` 找出 key 相同的 lane，组里 lane 号最小的那个用 `__popc` 算出组的大小，一次加上去：

```cpp
__inline__ __device__ void warp_add(unsigned int* bins, int active, int key, int lane_id) {
    const unsigned peers = __match_any_sync(active, key);
    if (lane_id == __ffs(peers) - 1) {          // __ffs 从 1 开始数
        atomicAdd(&bins[key], __popc(peers));
    }
}
```

初稿错了两处：`__ffs` 返回的位置从 1 开始数，要减一；在 `if (k < n4)` 分支里调用时用了全 1 的 mask。warp 级同步原语要求 mask 里的 lane 都执行到这条指令，分支里不一定所有 lane 都在，所以要先在分支外用 `__ballot_sync(0xffffffff, k < n4)` 得到会进分支的 lane，再把它当 mask 传进去；不要用 `__activemask()`，它不保证分支里的 lane 已经汇合。

改对之后，在 A100 SXM 80GB 上是 0.691 ms，同一台机器上 v2 是 0.141 ms，慢了 4.9 倍；LeetGPU 上 0.71 ms、48.8 百分位。原因在于均匀分布下，一个 warp 里 32 个值平均有多少个互不相同：

$$
256 \times \left(1 - \left(\tfrac{255}{256}\right)^{32}\right) \approx 30
$$

约 30 个，合并只省了约 6% 的原子操作，却给每个元素多加了一条 `MATCH.ANY`（SASS 里每个元素一条 `MATCH.ANY` 加一条 `ATOMS.ADD`），瓶颈从访存变成了指令。

那偏斜的输入呢？豆瓣原文说“测试数据不存在倾斜”。为此在 A100 SXM 80GB 上比了三种分布（N = 5000 万、256 个 bin、L2 冷、21 次取中位数，结果都和 CPU 逐 bin 对过）：

| 分布 | v2 | v3（`__match_any_sync`） |
|---|---|---|
| 均匀（性能测试） | 0.141 ms | 0.691 ms |
| Zipf(1.2) | 0.141 ms | 0.436 ms |
| 全部相同 | 0.141 ms | 0.141 ms |

v3 的耗时随 warp 内不同值的个数变化，越偏斜越快，但最好也只是和 v2 打平。更意外的是 v2 在偏斜输入下完全没有变慢：全部相同时，每个 warp 的 32 次 shared 原子加都落在同一个地址上，v2 仍然是 0.141 ms。这个 kernel 在 A100 上受访存限制，同地址原子加的排队被访存时间盖住了。所以“偏斜时要先在 warp 内聚合”这条经验，在这里并不成立，要先测再优化。

## 回头看代码

**块间合并的内存序写在了错误的地方。** `update_histogram` 里，`memory_order_release` 加在了累加值的那次原子加上，而计数器的 `atomicAdd` 是 relaxed 的。release 只保证它之前的读写不会被挪到它后面，管不到后面那次计数器加一；所以理论上，别的块可能先看到计数器加了一，后看到累加值的变化，最后完成的块就会读到少加了的结果。最后完成的块读结果时也没有 acquire。正确的写法是把 release 放在计数器上，最后完成的块用 acquire 读，比如计数器用 `acq_rel` 的 `fetch_add`：

```cpp
device_atomic(g_histogram[idx]).fetch_add(s_bin, cuda::memory_order_relaxed);
if (cuda::atomic_ref<unsigned, cuda::thread_scope_device>(g_done_blocks[idx])
        .fetch_add(1, cuda::memory_order_acq_rel) == gridDim.x - 1) {
    histogram[idx] = g_histogram[idx];
    // ……清零
}
```

第六篇 RMSNorm 里的 `acq_rel` 就是加在计数器上的，那里是对的。这道题实测一直是对的，我推测是因为两次原子操作都在 L2 上执行、又是同一个线程依次发出的，实际很难乱序，但这不是 CUDA 内存模型给的保证。仓库里的代码还没改。

**每个 bin 一个计数器，全局原子操作多了一倍。** 现在每个块对每个 bin 做两次全局原子操作（累加值一次、计数器一次），v2 的 3,052 个块一共约 156 万次。换成每个块只在合并完 256 个 bin 之后给一个计数器加一（中间用 `__syncthreads` 和 release 保证顺序），计数器那一半就省掉了。kernel 已经到了带宽的 90%，大概省不出多少时间，没有试。

## 小结

1. **先看瓶颈在哪。** 这道题读 200 MB，瓶颈是带宽，kernel 到了峰值的 90% 就基本到头了。
2. **shared memory 私有化是直方图最关键的一步**，比全局原子加快 17 倍。
3. **向量化读取、每个线程多读几个**，又快了 5.8 倍，同时减少了块间合并的原子操作。
4. **私有数组的下标取决于数据，就只能进 local memory。** 每线程一份直方图慢了 9 倍。
5. **warp 内聚合要看数据。** 均匀分布下一个 warp 里几乎没有相同的值，`__match_any_sync` 只多不少；偏斜时这个 kernel 也没有变慢，所以聚合没有用武之地。先测，再决定要不要优化。
6. **warp 级同步原语的 mask 必须是真正执行到这条指令的 lane**，分支里的用 `__ballot_sync` 在分支外求出来。

还没做的：把最终的跨步读取版 v2 提交到 LeetGPU；改正块间合并的内存序；试一下每个 warp 一份子直方图，看在偏斜输入下有没有变化。

## 前十题写完了

前十题到这里都写完了。回头看，有几条在不同的题里反复出现：

- **小规模的题，瓶颈在发射和同步**（SwiGLU、Softmax、RMSNorm、前缀和），少一次发射、少几个寄存器常常不起作用；**大规模的题才看带宽和算力**（矩阵转置、直方图、INT4 矩阵乘）。
- **“看起来该快”的改动，好几次实测都没有用**：SwiGLU 寄存器少了三成、前缀和少发一次 kernel、直方图的 warp 内聚合。每一次都是测了才知道。
- **本地评测比在线提交能看到的多**：保护区和 compute-sanitizer 能直接定位到越界的那一行，占用率、寄存器和 kernel 时间的报告，解释了很多分位数解释不了的事。
