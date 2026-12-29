---
title: "Iterative-GPTQ: Alternating Refinement of Integer Codes and Group Scales for Large Language Model Quantization"
url: /publications/iterative-gptq/
author: Junhao Zhang
affiliation: Independent Researcher
date: 2026-12-29
version: "1"
doi: 10.5281/zenodo.25743846
code: https://github.com/bryanzhang/Iterative-GPTQ
description: Iterative-GPTQ alternates GPTQ updates to integer codes with a joint least-squares fit of group scales for 3-bit and 4-bit language model quantization.
summary_zh: 针对大语言模型的 3 比特和 4 比特权重量化，Iterative-GPTQ 交替执行两步，先用 GPTQ 更新整数编码，再用最小二乘法联合拟合各组的缩放因子。
---

GPTQ sets each group scale before it knows which integer codes error compensation will produce. We revisit this decision using the GPTQ solver itself. Iterative-GPTQ first refits all group scales of an output row. It then alternates a fixed-grid GPTQ pass with a joint least-squares scale fit. A row accepts the pair only if its calibration error decreases after storing the signed scales in FP16. The first rejection stops that row. We evaluate five language models from 4B to 14B parameters with three calibration seeds, 128-weight groups and 16-bit activations. On WikiText-2, Iterative-GPTQ lowers perplexity relative to native GPTQ in GPTQModel 7.15.0 by 9.52% at three bits and 1.69% at four bits, using geometric means of within-model ratios. Relative to regularized OneCompression JointQ supplied with the same GPTQ candidate and an additional Clip-Optimize candidate, the reductions are 4.18% and 0.94%. Iterative-GPTQ has lower calibration error than JointQ in six of ten settings. Its solver uses 58.1% to 90.2% less time than JointQ but costs substantially more than one GPTQ pass. We use shared dense calibration inputs and evaluate decoded weights on 64 test windows of 512 tokens each.
