---
layout: default
title: 张健 · Jian (Thomas) Zhang
description: "机器学习工程师，做大模型推理：低比特 KV cache、GPU 内核，以及推理引擎里不报错的精度问题。"
lang: zh-CN
permalink: /zh/
alt_url: /
---
<div class="home" markdown="1">

{% include profile.html name="张健 · Jian (Thomas) Zhang" tagline="机器学习工程师，做大模型推理：低比特 KV cache、GPU 内核，以及推理引擎里不报错的精度问题。" %}

我做大模型推理：KV cache 量化、NVIDIA Hopper 上的注意力内核，以及排查推理引擎（vLLM、LMCache）不报错却答错的问题。

2026 年先后在字节跳动（智能体平台）和 TikTok USDS（用大模型智能体处理崩溃问题）实习。在此之前，我在北京一家教育科技公司做了三年机器学习工程师，把手写识别的词准确率从 93% 提高到 99.6%。博士毕业于中国科学院大学（中科院物理所），专业是凝聚态物理，研究强关联电子体系的数值方法。

## 论文

<ul class="pubs">
  <li><strong>Jian Zhang</strong>. Faster than FP8 Without FP4 Hardware: 4-bit KV-Cache Decoding on Hopper GPUs. <em>arXiv 预印本</em> arXiv:2611.30027 (2026). <a href="https://arxiv.org/abs/2611.30027">arXiv</a> · <a href="https://pypi.org/project/kv4-hopper/">PyPI</a> · <a href="https://github.com/thomaszhang2661/kv4-hopper">代码</a></li>
  <li><strong>Jian Zhang</strong>, Ming-Feng Tian, Guang-Xi Jin, Yuan-Feng Xu, Xi Dai. Implementation of LDA+Gutzwiller with Newton's method. <em>Chinese Physics B</em> 26, 017103 (2017). <a href="https://doi.org/10.1088/1674-1056/26/1/017103">doi</a></li>
</ul>

## 开源

状态截至 2026-12-09，按时间从新到旧。

| 条目 | 我做了什么，结果如何 | 状态 |
|---|---|---|
| FlashInfer [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152)、[#10098](https://github.com/flashinfer-ai/flashinfer/issues/10098) | 我提的 PR 和跟踪 issue：Hopper（SM90）上 NVFP4 KV cache 的 decode kernel。在 H200 上测的 6 个形状里，比 FlashInfer 自己更快的那个 FP8 decode kernel（XQA 或 FA2）快 1.19–2.10 倍（XQA 关闭 PDL 时为 1.19–1.80 倍）。 | PR 审查中 |
| BitDecoding [#8](https://github.com/OpenBitSys/BitDecoding/issues/8) | 发现 Hopper 上 K 投影路径的 CUDA kernel 只解码了 128 个 head 维度中的 32 个；提交了复现脚本。 | issue 未关闭 |
| vLLM [#70766](https://github.com/vllm-project/vllm/issues/70766) | 我提的 RFC：为 4-bit KV cache 提供一条快速的 Hopper 路径，kernel 放在 FlashInfer，vLLM 只做很薄的后端接入。 | 讨论中 |
| vLLM [#63081](https://github.com/vllm-project/vllm/pull/63081) | 为"第一层 key 偏置过大时启动告警"提供数据。FP8 KV cache 下，DeepSeek-R1-Distill-Qwen-7B 的 MATH-500 从 71.0% 掉到 0.5%，第 0 层保留 BF16 后恢复到 71.5%。在 llama.cpp 的 `f8_e4m3` cache 上交叉验证：按层校准缩放因子无效；10 个模型里，恰好是带第一层 key 偏置的 5 个崩溃。 | PR 未合入 |
| vLLM [#70274](https://github.com/vllm-project/vllm/pull/70274) | 我提的 PR：不依赖具体后端的端到端测试，检查请求读取自己的已缓存 KV、与更长的新 prompt 同批调度时答案不变。它在 main 上抓到 TurboQuant 的 bug（8/8 答案丢失），合入 #67789 的修复后通过。 | PR 未合入 |
| LMCache [#6701](https://github.com/LMCache/LMCache/pull/6701) | 证明缓存身份 bug 也覆盖 KV 的数据类型：fp8 和 int8 的缓存交叉读取，重启后输出乱码，且不报错。在 H200 上端到端测试了修复；因为几种 fp8 共用同一个 torch dtype，修复改用 dtype 字符串做键。 | 已合入 |
| vLLM [#54035](https://github.com/vllm-project/vllm/issues/54035) | 从调度层面复现：打开 batch invariance 后，FP8 KV + FlashAttention 下同一 prompt 的贪心输出随调度方式变化（0.33.0 上最少只有 8/16 不变），BF16 和 Triton 路径都是 16/16。 | issue 未关闭 |
| vLLM [#46461](https://github.com/vllm-project/vllm/pull/46461)、[#67789](https://github.com/vllm-project/vllm/pull/67789) | 证明 TurboQuant 的已缓存 KV bug（前缀缓存或分块 prefill 下答错，且不报错）同样影响 UltraQuant；在 H200 上端到端验证修复：两种触发方式都从 0/4 变为 4/4 答对。 | PR 未合入 |
| vLLM [#67176](https://github.com/vllm-project/vllm/issues/67176) | 我提的 RFC：UltraQuant 4 位 KV 的缩放常数；从 0.156 改成 0.2，同样的显存下，三个模型的 KL 散度降低 40–56%。 | 讨论中 |
| vLLM [#41343](https://github.com/vllm-project/vllm/issues/41343) | FP8 KV cache 为什么会让 Qwen2 系推理模型悄悄失效（第 0 层的 key 偏置），附测量数据和绕过办法。[文章](/2026/11/13/fp8-kv-cache-qwen2-vllm-zh/) | issue 未关闭 |
{: .oss}

## 经历

<ul class="cv">
  <li><span class="when">2026.05 – 2026.09</span><span class="what"><strong>机器学习工程师（实习）</strong>，TikTok USDS Joint Venture，圣何塞<small>用大模型智能体自动分析和修复崩溃（调试智能体配合代码修复智能体）：4 个版本里修掉 31 个根因，每日崩溃量下降约 90%。</small></span></li>
  <li><span class="when">2026.01 – 2026.04</span><span class="what"><strong>研究科学家（实习）</strong>，字节跳动，圣何塞<small>智能体平台：关键词加向量的混合技能检索（匹配技能用的上下文 token 减少约 95%，技能数超过 1000 时准确率不降），以及让长时间多智能体任务不再卡住的持久化待办插件。</small></span></li>
  <li><span class="when">2021.06 – 2024.08</span><span class="what"><strong>机器学习工程师</strong>，北京天学网教育科技股份有限公司<small>手写识别词准确率从 93% 提高到 99.6%，产品推广到 100 多所学校；做出产品的第一个中文手写识别功能。</small></span></li>
  <li><span class="when">2013 – 2018</span><span class="what"><strong>博士研究</strong>，中国科学院物理研究所<small>原有求解器会陷入循环、无法收敛，我改用牛顿法和解析梯度，计算时间减少 90%；第一作者发表于 Chinese Physics B。</small></span></li>
</ul>

## 教育

<ul class="cv">
  <li><span class="when">2024 – 2026</span><span class="what"><strong>计算机科学硕士</strong>，美国东北大学</span></li>
  <li><span class="when">2010 – 2018</span><span class="what"><strong>凝聚态物理博士</strong>，中国科学院大学</span></li>
  <li><span class="when">2006 – 2010</span><span class="what"><strong>物理学学士</strong>，兰州大学</span></li>
</ul>

## 文章

{% include post-list.html limit=5 %}

[全部文章 →](/zh/blog/)

</div>
