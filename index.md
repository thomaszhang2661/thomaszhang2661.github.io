---
layout: default
title: Jian (Thomas) Zhang
description: "ML engineer working on LLM inference: low-bit KV caches, GPU kernels, and silent accuracy bugs in serving engines."
alt_url: /zh/
redirect_from:
  - /about/
---
<div class="home" markdown="1">

{% include profile.html name="Jian (Thomas) Zhang" tagline="ML engineer working on LLM inference: low-bit KV caches, GPU kernels, and silent accuracy bugs in serving engines." %}

I work on LLM inference: KV-cache quantization, attention kernels on NVIDIA Hopper, and tracking down cases where serving engines (vLLM, LMCache) return wrong answers without an error.

In 2026 I interned at ByteDance on an agent platform and at TikTok USDS on LLM agents for crash triage. Before that I spent three years as a machine learning engineer at an education-technology company in Beijing, where I took English handwriting recognition from 93% to 99.6% word accuracy. I hold a Ph.D. in condensed matter physics from the University of Chinese Academy of Sciences (Institute of Physics), where I worked on numerical methods for strongly correlated electrons.

## Publications

<ul class="pubs">
  <li><strong>Jian Zhang</strong>. Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs. <em>arXiv preprint</em> arXiv:2611.30027 (2026). <a href="https://arxiv.org/abs/2611.30027">arXiv</a> · <a href="https://pypi.org/project/kv4-hopper/">PyPI</a> · <a href="https://github.com/thomaszhang2661/kv4-hopper">code</a></li>
  <li><strong>Jian Zhang</strong>, Ming-Feng Tian, Guang-Xi Jin, Yuan-Feng Xu, Xi Dai. Implementation of LDA+Gutzwiller with Newton's method. <em>Chinese Physics B</em> 26, 017103 (2017). <a href="https://doi.org/10.1088/1674-1056/26/1/017103">doi</a></li>
</ul>

## Open source

Status as of 2026-12-09.

| Item | What I did, and the result | Status |
|---|---|---|
| FlashInfer [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152), [#10098](https://github.com/flashinfer-ai/flashinfer/issues/10098) | My PR and tracking issue: a Hopper (SM90) decode kernel for the NVFP4 KV cache. On an H200 it is 1.19–2.10× faster than the faster of FlashInfer's own FP8 decode kernels (XQA and FA2) at the six shapes measured (1.19–1.80× with XQA's PDL off). | PR open, in review |
| SGLang [#56109](https://github.com/sgl-project/sglang/issues/56109), [#56127](https://github.com/sgl-project/sglang/pull/56127) | My issue: after `update_weights_from_disk(flush_cache=True)`, HiCache storage still serves KV computed with the old weights, so answers are wrong with no error. Validated the fix on 1.0.0: 0/16 → 16/16 correct. Also showed that a restart with new weights behind the same path still reproduces, which the fix does not cover. | Issue and fix PR open |
| LMCache [#7228](https://github.com/LMCache/LMCache/pull/7228) | End-to-end check of the fix on vLLM 0.33 + LMCache 0.5.9: after restarting from an fp8 to a bf16 KV cache on the same raw-block file, 0/32 prompts kept their answer; with the fix, mismatched blocks are treated as misses and 31/32 do. | Merged |
| vLLM [#70633](https://github.com/vllm-project/vllm/pull/70633), [#72696](https://github.com/vllm-project/vllm/pull/72696) | Showed on 0.34.0 that synchronous KV loads from the CPU offload tier return garbage on a model with Mamba layers (Qwen3.5-0.8B): 0/32 correct, against 32/32 with async loads and the same cache hits. Reran on nightly with each fix: both restore 32/32. | #72696 merged; #70633 open |
| vLLM [#49261](https://github.com/vllm-project/vllm/issues/49261) | Showed that the persistent KV offload cache still reuses KV across a model revision change on 0.34.0: after swapping the weights behind one path, all 32 answers are wrong (same-revision control: 1 lost). | Issue open (fix proposed in #56331) |
| BitDecoding [#8](https://github.com/OpenBitSys/BitDecoding/issues/8) | Found that the Hopper K-projection path decodes only 32 of 128 head dimensions in the CUDA kernel; filed a reproducer. | Issue open |
| vLLM [#70766](https://github.com/vllm-project/vllm/issues/70766) | My RFC: a fast Hopper path for 4-bit KV caches, with the kernel in FlashInfer and thin backend wiring in vLLM. | Open |
| vLLM [#63081](https://github.com/vllm-project/vllm/pull/63081) | Data for a startup warning on a large first-layer key bias. Under the FP8 KV cache, MATH-500 drops from 71.0% to 0.5% on DeepSeek-R1-Distill-Qwen-7B and recovers to 71.5% with layer 0 in BF16. Cross-check in llama.cpp's `f8_e4m3` cache ([#33359](https://github.com/ggml-org/llama.cpp/issues/33359)): calibrated per-layer scales do not help; of 10 checkpoints, exactly the five with a first-layer key bias collapse. | PR open |
| vLLM [#70274](https://github.com/vllm-project/vllm/pull/70274) | My PR: a backend-independent test that a request reading its own cached KV keeps its answer next to a longer fresh prompt. It catches the TurboQuant bug on main (8/8 answers lost) and passes with the fix in #67789. | PR open |
| vLLM [#61698](https://github.com/vllm-project/vllm/issues/61698), [#69042](https://github.com/vllm-project/vllm/pull/69042) | Data for the RFC on reproducible PR evals: logprob drift evals catch the FP8 layer-0 collapse but miss cache-path bugs (which led to the #70274 canary), plus rerun noise by KV dtype. Found that for TurboQuant and UltraQuant the drift eval's scored positions never read the quantized cache; the author confirmed and added it to the README's Limits. | RFC and PR open |
| LMCache [#6701](https://github.com/LMCache/LMCache/pull/6701) | Showed the cache-identity bug also covers the KV dtype: fp8 and int8 caches read across each other give garbage after a restart, with no error. Tested an earlier version of the fix end to end on H200 and pointed out that fp8 variants share one torch dtype; the merged fix keys on the dtype string. | Merged |
| vLLM [#54035](https://github.com/vllm-project/vllm/issues/54035) | A scheduling-level reproduction: with batch invariance on, FP8 KV + FlashAttention keeps as few as 8/16 prompts' greedy tokens across schedules (0.33.0); the BF16 and Triton paths stay at 16/16. | Issue open |
| vLLM [#46461](https://github.com/vllm-project/vllm/pull/46461), [#67789](https://github.com/vllm-project/vllm/pull/67789) | Showed TurboQuant's cached-KV bug (wrong answers under prefix caching or chunked prefill, no error) also affects UltraQuant; validated the fix end to end on H200: 0/4 → 4/4 correct on both triggers. | PRs open |
| vLLM [#67176](https://github.com/vllm-project/vllm/issues/67176) | My RFC: UltraQuant's 4-bit KV scale constant. Changing 0.156 to 0.2 lowers KL divergence by 40–56% on three models at the same memory. | Open |
| vLLM [#41343](https://github.com/vllm-project/vllm/issues/41343) | Why the FP8 KV cache silently breaks Qwen2-family reasoning models (layer 0's key bias), with measurements and a workaround. [Post](/2026/11/13/fp8-kv-cache-qwen2-vllm/) | Issue open |
{: .oss}

## Experience

<ul class="cv">
  <li><span class="when">2026.05 – 2026.09</span><span class="what"><strong>Machine Learning Engineer Intern</strong>, TikTok USDS Joint Venture, San Jose<small>An LLM-agent pipeline for crash triage and repair (a debugging agent paired with a code-fix agent); its fixes shipped across several releases and resolved a large share of recurring crashes.</small></span></li>
  <li><span class="when">2026.01 – 2026.04</span><span class="what"><strong>Research Scientist Intern</strong>, ByteDance, San Jose<small>Agent platform: hybrid keyword + vector skill retrieval (about 95% fewer context tokens, accuracy held past 1,000 skills), and a persistent to-do plugin for long multi-agent tasks.</small></span></li>
  <li><span class="when">2021.06 – 2024.08</span><span class="what"><strong>Machine Learning Engineer</strong>, Beijing TianXuewang Education Technology Co., Ltd.<small>English handwriting recognition from 93% to 99.6% word accuracy, used in more than 100 schools; the product's first Chinese handwriting recognition.</small></span></li>
  <li><span class="when">2013 – 2018</span><span class="what"><strong>Ph.D. researcher</strong>, Institute of Physics, Chinese Academy of Sciences<small>Replaced a solver that cycled without converging with Newton's method and an analytic gradient (90% less compute time); published in Chinese Physics B.</small></span></li>
</ul>

## Education

<ul class="cv">
  <li><span class="when">2024 – 2026</span><span class="what"><strong>M.S., Computer Science</strong>, Northeastern University</span></li>
  <li><span class="when">2010 – 2018</span><span class="what"><strong>Ph.D., Condensed Matter Physics</strong>, University of Chinese Academy of Sciences (M.S.–Ph.D. program)</span></li>
  <li><span class="when">2006 – 2010</span><span class="what"><strong>B.S., Physics</strong>, Lanzhou University</span></li>
</ul>

## Writing

{% include post-list.html limit=5 %}

[All posts →](/blog/)

</div>
