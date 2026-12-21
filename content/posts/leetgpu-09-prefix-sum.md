---
title: "LeetGPU CUDA 练习（9）：前缀和，从和树到 decoupled look-back"
date: 2026-12-04T11:58:00+08:00
migrated: 2026-12-09
original:
  platform: 豆瓣
  url: "https://www.douban.com/topic/507655871/"
  note: "本文补充了本地评测的数据、对照实验和事后对论文的核对。"
draft: false
math: true
series: ["LeetGPU CUDA 练习"]
tags: ["CUDA", "LeetGPU", "性能优化", "kernel", "Scan", "前缀和"]
summary: "前缀和的难点在块与块之间传递前缀。先用一棵 32 叉的和树做了三个 kernel 的版本，少发一次 kernel 没用，缩短串行链上每一步的延迟才有用；再换成 CUB 用的 decoupled look-back，一个 kernel、只读一遍输入，调参后在 1 亿个数上到了 memcpy 的 95%。本地 0.086 → 0.0123 ms，LeetGPU 0.03 ms、94.3 百分位。"
---

{{< series-nav >}}

第九题是 Prefix Sum，对 float32 数组求前缀和。和前面的逐元素、规约类题目不同，这里每个输出都依赖它前面的全部输入，块与块之间必须传递前缀，这条串行的依赖链决定了速度。前后做了 7 个版本：先是一棵 32 叉的和树、三个 kernel，后来换成 NVIDIA 2016 年论文里的 decoupled look-back，一个 kernel 做完。代码在 <https://github.com/bryanzhang/leetgpu-cuda/tree/main/prefix-sum>。

## 题目和上限

签名是 `extern "C" void solve(const float* input, float* output, int N)`，求 inclusive 前缀和：

$$
\text{output}_i = \sum_{j=0}^{i} \text{input}_j
$$

参考答案是 `torch.cumsum`，逐元素按 atol = rtol = 0.01 判定。N 最大 1 亿；性能测试 N = 250,000，输入在 (−100, 100) 均匀分布。

读 1 MB、写 1 MB，按 A100 的峰值带宽约 1.3 µs；在本地，同样 1 MB 的设备内 `cudaMemcpy` 也要 8.2 µs。所以和 Softmax、RMSNorm 一样，瓶颈在发射和跨块传递前缀，不在带宽。误差余量很宽：25 万个数全部顺序用 FP32 累加，最差的元素也只用到误差上限的 5%，求和顺序怎么换都不会出问题。

| 版本 | 做法 | 本地（L2 冷） | LeetGPU |
|---|---|---|---|
| v0 | 32 叉和树 + 每个线程顺序算 32 个输出 | 0.086 ms | 0.10 ms，64.3 百分位 |
| v1 | 一个线程一个输出，`__shfl_up_sync` 做 warp 内扫描 | 0.0205 ms | 0.03 ms，87.7 百分位 |
| v2 | v1 的规约改用 `float4` 读 | 0.0205 ms | — |
| v3 | 最后完成的块顺手算上层，3 个 kernel 减到 2 个 | 0.0205–0.0215 ms | — |
| v4 | v1 加上 Blelloch 的 down-sweep | 0.0164 ms | 提升不明显 |
| v5 | decoupled look-back，单 kernel，每块 2048 个数 | 0.0133 ms | — |
| v6 | v5 调参：每块 6144 个数，读写经 shared memory 合并 | 0.0123–0.0133 ms | 0.03 ms，94.3 百分位 |

本地 L2 热的数字在这么小的负载上不稳定（同一份 v1 测三次是 21.5 / 21.5 / 31.7 µs，原因没查实），L2 冷稳定，所以表里用 L2 冷。

## v0：32 叉的和树

很自然想到树状数组或线段树：用 warp 规约建一棵每层 32 叉的和树，第 0 层每个节点是 32 个数的和（一个 warp），第 1 层每个节点是 1024 个数的和（一个块），依此类推。N = 250,000 时四层分别有 7,813、245、8、1 个节点。`reduce_tree_sums` 每次发射算两层：先 warp 内规约，再块内规约。

然后 `prefix_sum` 让每个线程负责连续 32 个输出：先沿着树往上，把每一层左边的兄弟节点加起来，得到前面所有数的和，再顺序累加自己的 32 个数：

```cpp
for (int tid_mask = tid; tid_mask != 0; tid_mask >>= 5, ++curr_level) {
    for (int i = 0; i < (tid_mask & 31); ++i) {
        sum += g_tree_sums[curr_level][(tid_mask & ~31) + i];
    }
}
```

第一版错了三处：满 32 个数的分支写成了 exclusive；累加兄弟节点时漏了组的起点；上层的和在同一个 kernel 里跨块计算，没有同步。改版后又出了两个问题：host 代码直接读 `__device__` 变量（段错误），以及一个循环没有结束条件。都改正后通过。

本地 0.086 ms，大部分时间花在 `prefix_sum` 上（75 µs）。原因是每个线程顺序处理 32 个数，同一个 warp 里相邻线程的地址相隔 128 字节，读写都没有合并；而且总共只有 8 个块，GPU 大部分是空的。LeetGPU 上 0.10 ms，64.3 百分位。

## v1：一个线程一个输出

改成一个线程一个输出：warp 内用 `__shfl_up_sync` 做扫描（Hillis-Steele 的写法，5 步扫完 32 个数），前面所有 warp 的和仍然从树上取。这是我第一次用这个洗牌指令：

```cpp
for (int offset = 1; offset < 32; offset *= 2) {
    float v = __shfl_up_sync(0xffffffff, my_value, offset);
    if (lane_id >= offset) {
        my_value += v;
    }
}
```

读写合并了，块数从 8 个增加到 245 个，`prefix_sum` 从 75 µs 降到 7.7 µs，快了将近 10 倍。整体 0.0205 ms，其中三个 kernel 本身约 13 µs（3.5 + 2.0 + 7.7 µs），其余是计时、发射和 kernel 之间的空隙。LeetGPU 上 0.03 ms，87.7 百分位。

## v2、v3：没有用的两次尝试

**v2** 让 `reduce_tree_sums` 每个线程用 `float4` 读 4 个数，这个 kernel 从 3.5 µs 降到 2.9 µs，整体却没变。

**v3** 让第一个 kernel 里最后完成的块（`__threadfence` 加 `atomicAdd` 领号）顺手把上面几层算完，kernel 从 3 个减到 2 个，整体还是没变。这和之前做 Softmax 时的结论一样：kernel 是异步发射的，早就排好了队，两次之间只有约 1 µs 的空隙；而第二次发射里那 2 µs 的串行工作挪进了第一个 kernel 的最后一个块，这个 kernel 从 3.5 µs 变成了 6.1 µs，正好抵消。

这两次说明，时间花在一条串行的关键路径上：所有块算出自己的和 → 一个块往上算完整棵树 → `prefix_sum`。少发一次 kernel，这段串行的工作还在。

## v4：Blelloch 的 down-sweep

v1 的 `prefix_sum` 里，每个 warp 要沿着树一层层读兄弟节点，最多 31 + 31 + 7 个，而且是一个接一个地读，延迟一次次叠加。先做了一个实验：改成 32 个 lane 并行读兄弟节点、再做一次 warp 规约，每层只剩一次读取的延迟，`prefix_sum` 从 8 µs 降到 5.7 µs，整体 0.0184 ms。

更彻底的办法是 Blelloch 的 down-sweep，按 32 叉来做：

- 往上只规约到一个块装得下的那一层。N = 250,000 时就是第 1 层的 245 个块和。
- `scan_top_level` 用一个块把这一层原地改成 exclusive 前缀，替代第二次 `reduce_tree_sums`。
- N 超过 100 万时，再逐层发 `downsweep_level`，每个节点的前缀 = 父节点的前缀 + 组内左边兄弟的和。

这样 `prefix_sum` 不用再沿着树往上读，每个线程只读一次自己块的偏移，块内各 warp 的偏移由 warp 0 在 shared memory 里扫描：

```cpp
const float block_offset = gridDim.x > 1 ? g_tree_sums[1][blockIdx.x] : 0.0f;
const float my_value = warp_inclusive_scan(tid < N ? input[tid] : 0.0f);
if (lane_id == 31) s_warp[warp_id] = my_value;
__syncthreads();
if (warp_id == 0) {
    const float w = s_warp[lane_id];
    s_warp[lane_id] = warp_inclusive_scan(w) - w;   // exclusive warp offsets
}
__syncthreads();
if (tid < N) output[tid] = block_offset + s_warp[warp_id] + my_value;
```

`prefix_sum` 从 7.7 µs 降到 3.5 µs，整体 0.0164 ms，比 v1 快 20%，仍然是 3 个 kernel（3.9 + 2.1 + 3.5 µs）。顺手修了一个越界：N 接近 1 亿时，最后一个块尾部的 warp 会越界写第 0 层。后来发现第 0 层的 warp 和已经没有人读了，就删掉了它（12.5 MB）和用不到的第 4、5 层，树的存储从约 13 MB 降到 0.4 MB，速度不变。为了确认结果对，又用 [−100, 100] 的整数做输入（在 FP32 里求和是精确的），测了 N = 1 到 1 亿共 17 个规模，结果和精确值完全一致。

在本地 A100 40GB 上效果明显，提交到 LeetGPU 上却提升不明显。在这么小的规模上，LeetGPU 的计时里大概有二十微秒左右的固定开销，本地快的那 4 µs 很容易被淹没。

顺便理一下几种扫描算法和这几个版本的对应关系：

- **warp 内**：用 Hillis-Steele。它的工作量是 O(n log n)，但 32 个 lane 本来就同步执行，shuffle 一步就是一层，5 步扫完，多做的加法不花额外时间。
- **块和块之间**：这一层才需要在意工作量。`reduce_tree_sums` 相当于 32 叉的 up-sweep；v1 的 `prefix_sum` 往下走是线段树式的查询，每个 warp 每层自己加最多 31 个左兄弟，相邻 warp 重复加同一批；v4 先在每层做一次 exclusive scan，就是 Blelloch 的 down-sweep，每层只读一个值。

## v5：decoupled look-back

**v5 和 v6 的代码骨架是大模型提供的，我主要是学习参考。**

在 v4 的结构上已经很难再快了：三个 kernel 意味着输入要读两遍，加上树的读写，总共大约 3n 的全局内存访问，中间还有一段只用一个块的串行计算。v5 换成 Merrill 和 Garland 2016 年的论文 [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)（NVIDIA NVR-2016-002），CUB 的 `DeviceScan` 用的就是它。论文说只要一个 kernel、读一遍输入写一遍输出，速度可以接近 memcpy。我的第一直觉是这要用大量的原子操作，应该更慢，结果被事实打脸了。

做法是每个块负责一段输入（tile），按下面的顺序走：

1. 扫描自己的 tile，得到 tile 的和；
2. **立刻发布 A**（aggregate，本 tile 的和），这一步不等任何人；
3. **向前看（look-back）**：从紧挨着的前一个 tile 开始往前查。遇到 A 就把它加上、继续往前；遇到 P（inclusive prefix，该 tile 及之前所有数的和）就加上、停止；遇到还没发布的就等；
4. 发布 P = 前面所有数的和 + 本 tile 的和；
5. 把前缀加到每个输出上，写回。

关键在第 2 步。如果每个块都等前一个块的完整前缀（论文里叫 chained scan），那就是一条从第一个块到最后一个块的串行链；而 A 只取决于本 tile 自己，每个块一开始就能发布，所以向前看时等的只是前面的块算完各自的和，不用等它们拿到前缀。代价是一些重复的加法：最坏情况下，一个块要把前面所有块的 A 都加一遍。

v5 的实现：

- **每块 256 个线程，每个线程连续 8 个数**，一个 tile 2048 个数。每个线程先在寄存器里扫描自己的 8 个数，warp 内用 shuffle 扫描线程的和，再由 warp 0 扫描 8 个 warp 的和。
- **状态字 64 位**：高 32 位是 `(epoch << 2) | flag`，低 32 位是 float 值，一次写入。这样读的一方不可能看到“标志是新的、值还是旧的”，不需要在写值和写标志之间插内存屏障（论文 4.4 节的 fence-free descriptor updates）。
- **epoch**：每次调用 `solve()` 加一，上一次调用留下的状态因为 epoch 不同，读起来就是“还没发布”，所以状态数组从来不用清零。论文的做法是每次扫描前先把所有状态初始化成“无效”，CUB 为此在扫描 kernel 之前单独发一个初始化 kernel；用 epoch 就省掉了这次发射。
- **一次看 32 个前驱**（论文里的 parallelized look-back）：warp 0 的 lane i 读第 tile − 1 − i 个状态，用 `__any_sync` 等到窗口里没有未发布的，再用 `__ballot_sync` 找出哪些是 P、`__ffs` 取最近的一个，把它和中间那些 A 加起来就结束；32 个全是 A，就全部加上，窗口再往前挪 32 个：

```cpp
for (int base = tile - 1;; base -= 32) {
    const int t = base - lane;          // lane 0 is the nearest predecessor
    unsigned flag;
    float value;
    do {
        if (t < 0) {                    // before the first tile: an empty prefix
            flag = FLAG_PREFIX;
            value = 0.0f;
        } else {
            const unsigned long long s = *reinterpret_cast<volatile unsigned long long*>(&g_status[t]);
            const unsigned tag = static_cast<unsigned>(s >> 32);
            flag = (tag >> 2) == epoch ? (tag & 3u) : 0u;
            value = __uint_as_float(static_cast<unsigned>(s));
        }
    } while (__any_sync(FULL, flag == 0));
    const unsigned prefix_lanes = __ballot_sync(FULL, flag == FLAG_PREFIX);
    const int stop = prefix_lanes ? __ffs(prefix_lanes) - 1 : 31;   // nearest P, or the whole window
    exclusive += warp_sum(lane <= stop ? value : 0.0f);
    if (prefix_lanes) return exclusive;
}
```

本地 0.0133 ms，kernel 本身 6.5–7.2 µs，比 v4 又快了近 20%。但在 1 亿个数上是 1.05 ms，只有 memcpy 的 56%，离论文说的“接近 memcpy”还差得远。

这种单趟的写法还有一个好处，论文里也提到了：适合原地做 stream compaction。一个块向前看结束时，前面的块至少都发布了 A，也就是都已经读完了各自的输入，这时把结果写到压缩后的位置，不会覆盖别人还没读的数据。三趟的写法做不到这一点，因为最后一趟各块之间没有先后保证。前缀和本身又是 stream compaction、top-p 采样、MoE token 分发的基础步骤。

### 为什么用领号，而不用 blockIdx.x

每个块负责哪个 tile，是开头用 `atomicAdd(&g_next_tile, 1)` 领号决定的（领到最后一号的块把计数器清零，留给下一次调用），而不是直接用 `blockIdx.x`。原因是 CUDA 不保证按块号的顺序派发。如果直接用块号，可能出现 SM 上已经驻留的块都在等前面的某个 tile，而负责那个 tile 的块要等它们退出才能被调度，就死锁了。领号是在块开始运行之后，所以比我小的号一定属于已经在运行的块，它们发布 A 不依赖任何人，不会死锁。

论文 4.4 节（Virtual processors）讲的就是这个问题，给的办法正是在块开始时对一个全局计数器做原子加、领一个号。CUB 的实现则是直接从块号算 tile 号，依赖硬件实际上按块号顺序派发。我当时记下的是，直接用块号能快几百纳秒，不过这个数没有留下测试记录。依赖派发顺序也确实出过问题：[CCCL issue #1201](https://github.com/NVIDIA/cccl/issues/1201)（2023 年 12 月）里，一些基于 decoupled look-back 的算法在二维 grid 上按 `blockIdx.x * gridDim.y + blockIdx.y` 算 tile 号，默认 y 变化最快，而硬件实际先派发 x，于是一个块等的前驱要很久以后才会被调度，可能卡死。issue 里估计要到约 2^37 个元素这样的规模才会触发，截至写这篇时还没有关闭。

## v6：块变大，读写合并

v5 慢在哪里，先用对照实验找：把向前看去掉（结果是错的，只为测时间），在 1 亿个数上 v5 已经是 memcpy 的 98%。所以其他部分都不慢，慢在每个块一次的向前看：它是每个 tile 一份的固定成本，而且后面的块要等前面的块发布 A。v6 就针对这两点调参：

- **tile 变大**：每个线程 24 个数，一个 tile 6144 个，tile 数是原来的三分之一，向前看的固定成本被摊薄。再往上就撞到寄存器了：每线程 28 个数时用到 64 个寄存器；32 个要 69 个，每个 SM 只能放 3 个块而不是 4 个，反而变慢。另外 512 线程 × 8 个比 256 线程 × 16 个慢，关键是每个线程同时在途的读请求有多少。
- **读写经 shared memory 合并**：v5 每个线程用两条 `float4` 读自己连续的 8 个数，一个 warp 的一条读指令跨了 1 KB，涉及的缓存行是连续读 512 字节的两倍。v6 先让每条 `float4` 指令读连续的 512 字节，存进 shared memory，再让每个线程取自己连续的 24 个数；写回也同样经过 shared memory。读得快，块就能更早地发布 A，后面等它的块也就更早开始。

1 亿个数时，v6 用 0.620 ms，1,291 GB/s，是 memcpy 的 95%（v5 是 56%）。性能测试的 N = 250,000 上是 0.0123–0.0133 ms，kernel 本身 6.0–6.4 µs：只有 41 个块，108 个 SM 大部分空着，比 v5 只快了约 1 µs，而同样大小的 memcpy 本身就要 8.2 µs。这么小的数据，瓶颈还是发射和延迟。

LeetGPU 上 0.03 ms，94.3 百分位（v1 也显示 0.03 ms，但只有 87.7）。提交详情里是 61 个寄存器、24,616 B 的 shared memory，和本地一致。分位已经很高了，但离排行榜前三还有一段差距，而前三的实现看不到；我当时能找到的公开代码里，没有比这个更快的。

## 回头看代码

这次复查发现了三处值得记下来的地方，都不影响这道题的结果：

**浮点结果每次运行不一定逐位相同。** v5、v6 向前看时，停在哪个 P 取决于当时哪些块已经发布了，所以加法的顺序会随调度变化，同样的输入，两次运行的最后几位可能不同。论文的结论部分也专门提到了这一点。这道题的误差余量很宽，没有影响；整数输入的精确测试 v5 也全部通过，是因为只要部分和不超过 2^24，整数在 FP32 里求和就没有舍入，顺序无关。v0 到 v4 的求和顺序是固定的，没有这个问题。如果需要逐位可复现，比如对比两次训练的输出，就不能用这种写法。

**状态跨调用保存在全局变量里。** 领号的计数器 `g_next_tile` 是 `__device__` 全局变量，epoch 是 host 端的 `static` 变量，状态数组也只有一份。这默认了同一时刻只有一个调用。两个 stream 同时调 `solve()`，会共用计数器和状态数组：号会在两次调用之间交错发放，计数器的清零也会乱；一个块等的前驱可能被另一次调用的块领走了，那个块按自己的 epoch 发布状态，这个块就永远等不到，结果出错甚至卡死。CUB 的做法是让调用方传进临时存储，每次先发一个初始化 kernel，就没有这个问题，代价是多一次发射。另外，epoch 只有 30 位，调用约 10.7 亿次后会回绕，理论上旧状态可能被当成新的，实际上可以忽略。

**豆瓣原文里关于论文的一句话不对。** 原文写的是“直接用 blockIdx.x 可以快几百纳秒（论文中就这么实现）”。核对论文后，论文建议的恰恰是领号，直接用块号的是 CUB 的实现。上一节已经按论文改正。

## 小结

1. **前缀和的瓶颈是跨块传递前缀的那条串行链，不是带宽。** 少发一次 kernel 没有用（v3），因为串行的工作还在；缩短链上每一步的延迟才有用（v4，每个线程只读一次）。
2. **合并访存和并行度比算法本身重要。** v0 到 v1，只是改成一个线程一个元素，最慢的那个 kernel 就快了将近 10 倍。
3. **decoupled look-back 等的是前驱的块和，不是前驱的完整前缀。** 它在大 N 上能接近 memcpy，但要调参，v5 的原始参数只有 56%。先用对照实验确认慢在向前看，再去摊薄它、缩短它。
4. **tile 号要用领号，不能依赖块的派发顺序。** CUDA 不保证派发顺序；CUB 依赖了这个顺序，就出过 #1201。

还没做的：

- 本地用 `cub::DeviceScan::InclusiveSum` 写一个参照（不能提交），看 NVIDIA 官方实现在 N = 250,000 上要多少微秒；
- 小 N 时 tile 大小按 N 来选：现在的参数是按 1 亿调的，25 万个数时只有 41 个块；
- 前缀和的应用题：Stream Compaction、Top-p Sampling。

下一篇是直方图，这个系列的最后一篇。
