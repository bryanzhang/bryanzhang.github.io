---
title: "About"
summary: "Research, engineering experience, and education of Junhao Zhang"
hideAuthor: true
ShowToc: false
ShowReadingTime: false
ShowBreadCrumbs: false
comments: false
---

I'm **Junhao Zhang**, an independent researcher based in China. I study post-training quantization and model compression for large language models, with a focus on preserving accuracy at low bit widths.

## Preprints

Junhao Zhang. [Iterative-GPTQ: Alternating Refinement of Integer Codes and Group Scales for Large Language Model Quantization](/publications/iterative-gptq/). Zenodo, 2026. [DOI 10.5281/zenodo.25743846](https://doi.org/10.5281/zenodo.25743846)

Iterative-GPTQ alternates between updating integer weight codes and jointly refitting group scales. It keeps an update for a given row only if that row's calibration error decreases after the scales are stored in FP16. [Experiment code](https://github.com/bryanzhang/Iterative-GPTQ)

## Engineering background

I've spent 15 years building search, recommendation, and machine learning infrastructure. As Chief Search Architect at Meituan, I led the teams that built Augur, an online inference framework, and Poker, a machine learning platform. At Tuhu, I led the Intelligent Engine team, where we optimized distributed training and online inference for search and recommendation models.

## Education

B.Eng. in Software Engineering, Xiamen University, 2004–2008

## Elsewhere

My engineering posts include measurements and commands to reproduce the experiments. The earlier posts on this site are translations of articles I originally published in Chinese on [Douban](http://www.douban.com/people/bryan1986/notes).

- [inference-bench](https://github.com/bryanzhang/inference-bench) (2026): SGLang vs vLLM serving benchmark on one A100 with Qwen2.5-7B — 90 runs, with data, scripts and analysis.
- [Augur: building the online model inference framework for Meituan Search](https://tech.meituan.com/2020/07/16/Augur.html) (Meituan Tech Blog, 2020, in Chinese; co-author): design of the Augur inference framework and the Poker platform. The 4th most-read technical article of 2020 on the Meituan Tech Blog.

## Contact

- Email: <johnhall@126.com>
- GitHub: [bryanzhang](https://github.com/bryanzhang)
- LinkedIn: [junhao-zhang](https://www.linkedin.com/in/junhao-zhang-0b892436/)
