---
layout: default
title: Jian (Thomas) Zhang
description: ML engineer working on LLM inference and agent systems.
alt_url: /zh/
redirect_from:
  - /about/
---
<div class="home" markdown="1">

{% include profile.html name="Jian (Thomas) Zhang" tagline="ML engineer working on LLM inference and agent systems." %}

I work on LLM inference: KV-cache quantization, attention kernels on NVIDIA Hopper, and serving with vLLM. I also build LLM agent systems.

In 2026 I interned at ByteDance on an agent platform and at TikTok USDS on LLM agents for crash triage. Before that I spent three years as a machine learning engineer at an education-technology company in Beijing, where I took handwriting recognition from 93% to 99.6% word accuracy. I hold a Ph.D. in condensed matter physics from the University of Chinese Academy of Sciences (Institute of Physics), where I worked on numerical methods for strongly correlated electrons.

## Publications

<ul class="pubs">
  <li><strong>Jian Zhang</strong>. Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them. <em>arXiv preprint</em> arXiv:2611.30027 (2026). <a href="https://arxiv.org/abs/2611.30027">arXiv</a> · <a href="https://github.com/thomaszhang2661/kv4-hopper">code</a></li>
  <li><strong>Jian Zhang</strong>, Ming-Feng Tian, Guang-Xi Jin, Yuan-Feng Xu, Xi Dai. Implementation of LDA+Gutzwiller with Newton's method. <em>Chinese Physics B</em> 26, 017103 (2017). <a href="https://doi.org/10.1088/1674-1056/26/1/017103">doi</a></li>
</ul>

## Open source

- vLLM [#41343](https://github.com/vllm-project/vllm/issues/41343): why the FP8 KV cache silently breaks Qwen2-family reasoning models (layer 0's key bias), with measurements and workarounds.
- vLLM [#63081](https://github.com/vllm-project/vllm/pull/63081): data for the startup warning on a large first-layer key bias. Under the FP8 KV cache, MATH-500 drops from 71.0% to 0.5% on DeepSeek-R1-Distill-Qwen-7B and recovers to 71.5% with layer 0 kept in BF16. A check in a second engine (llama.cpp's new `f8_e4m3` cache) shows that calibrated per-layer scales do not help, keeping layer 0 does, and across 10 checkpoints exactly the five with a first-layer key bias collapse.
- vLLM [#67176](https://github.com/vllm-project/vllm/issues/67176): UltraQuant's 4-bit KV scale constant; changing 0.156 to 0.2 lowers KL divergence by 40–56% on three models at the same memory.
- vLLM [#46461](https://github.com/vllm-project/vllm/pull/46461), [#67789](https://github.com/vllm-project/vllm/pull/67789): showed that TurboQuant's cached-KV bug (wrong answers under prefix caching or chunked prefill, with no error) also affects UltraQuant, and validated the fix end to end on H200 (0/4 → 4/4 correct on both triggers).
- vLLM [#54035](https://github.com/vllm-project/vllm/issues/54035): a scheduling-level reproduction of the FP8 KV + FlashAttention mismatch: with batch invariance on, the same prompt's greedy tokens depend on how it is scheduled (as few as 8/16 prompts unchanged on 0.33.0), while the BF16 and Triton paths stay at 16/16.
- LMCache [#6701](https://github.com/LMCache/LMCache/pull/6701): showed that the cache-identity bug also covers the KV-cache dtype (fp8 and int8 per-token-head caches read across each other give garbage after a restart, with no error), tested the fix end to end on H200, and pointed out that fp8 variants share one torch dtype; the fix now keys on the dtype string.
- vLLM [#70274](https://github.com/vllm-project/vllm/pull/70274) (draft): a backend-independent end-to-end test that a request reading its own cached KV keeps its answer next to a longer fresh prompt; it catches the TurboQuant bug on main (8/8 answers lost) and passes with the fix in #67789.
- FlashInfer [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152) (under review), tracking issue [#10098](https://github.com/flashinfer-ai/flashinfer/issues/10098): a Hopper (SM90) decode kernel for the NVFP4 KV cache on FlashInfer's experimental track; on an H200 it is 1.17–2.13× faster than the faster of FlashInfer's own FP8 decode kernels (XQA and FA2) at the six shapes measured.
- vLLM [#70766](https://github.com/vllm-project/vllm/issues/70766) (RFC): a fast Hopper path for 4-bit KV caches, with the kernel in FlashInfer and thin backend wiring in vLLM.

## Experience

<ul class="cv">
  <li><span class="when">2026.05 – 2026.09</span><span class="what"><strong>Machine Learning Engineer Intern</strong>, TikTok USDS Joint Venture, San Jose<small>An LLM-agent pipeline for crash triage and repair (a debugging agent paired with a code-fix agent): 31 root causes fixed across 4 releases, daily crashes down about 90%.</small></span></li>
  <li><span class="when">2026.01 – 2026.04</span><span class="what"><strong>Research Scientist Intern</strong>, ByteDance, San Jose<small>Agent platform: hybrid keyword + vector skill retrieval (about 95% fewer context tokens, accuracy held past 1,000 skills), and a persistent to-do plugin for long multi-agent tasks.</small></span></li>
  <li><span class="when">2021.06 – 2024.08</span><span class="what"><strong>Machine Learning Engineer</strong>, Beijing TianXuewang Education Technology Co., Ltd.<small>Handwriting recognition from 93% to 99.6% word accuracy, used in more than 100 schools; the product's first Chinese handwriting recognition.</small></span></li>
  <li><span class="when">2013 – 2018</span><span class="what"><strong>Ph.D. researcher</strong>, Institute of Physics, Chinese Academy of Sciences<small>Replaced a solver that cycled without converging with Newton's method and an analytic gradient (90% less compute time); published in Chinese Physics B.</small></span></li>
</ul>

## Education

<ul class="cv">
  <li><span class="when">2024 – 2026</span><span class="what"><strong>M.S., Computer Science</strong>, Northeastern University</span></li>
  <li><span class="when">2010 – 2018</span><span class="what"><strong>Ph.D., Condensed Matter Physics</strong>, University of Chinese Academy of Sciences</span></li>
  <li><span class="when">2006 – 2010</span><span class="what"><strong>B.S., Physics</strong>, Lanzhou University</span></li>
</ul>

## Writing

{% include post-list.html limit=5 %}

[All posts →](/blog/)

</div>
