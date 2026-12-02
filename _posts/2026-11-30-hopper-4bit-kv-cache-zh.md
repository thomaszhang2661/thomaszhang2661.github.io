---
layout: post
title: "在 Hopper 上开 4-bit KV cache，decode 可能比 FP8 还慢：原因和解法"
date: 2026-11-30
lang: zh-CN
description: "H200 上 vLLM 的 4-bit KV cache decode 比 FP8 还慢：Hopper 没有 FP4 硬件，软件解包超出了每字节约 7 条指令的预算。围绕这个预算设计的 kernel，以及它在 vLLM 里带来的效果。"
image: /assets/hopper_issue_budget.png
tags: [kv-cache, quantization, vllm, cuda]
---

[English version](/2026/11/30/hopper-4bit-kv-cache/)

如果你在 H100 或 H200 上用 vLLM 0.33 部署模型，为了多放一些 token 打开了它的两种 4-bit KV cache 之一（`nvfp4`，由 FlashInfer 解码；或 `ultraquant_4bit`，由 Triton 解码），那你很可能在 decode 速度上付出了代价。Hopper 没有 FP4 硬件，每个 4-bit 值都要在 attention kernel 里用软件解包、乘上缩放因子，而 H200 留给这件事的空间非常小。这篇文章讲时间花在了哪里，以及能解决这个问题的 kernel 长什么样。代码（Apache-2.0）和完整报告的链接在文末。

## 一张表看清问题

下面是 H200 上 batch 32、上下文 16K 时，各个 decode kernel 调用一次的情况。一次调用计算的是**全部 32 条序列在一个 decode 步里的一层 attention**：32 个新 token 各自和自己之前的 16,384 个 token 做 attention，层的形状取 Llama-3.1-8B（8 个 KV head，head 维度 128）。字节数是 kernel 必须从 KV cache 读出的量，除以 H200 的 4.8 TB/s，就是这次调用理论上最快能多快。

| Kernel | 每次调用读取的 KV 字节 | 满带宽下的时间 | 实测 | 用到的带宽比例 |
|---|---|---|---|---|
| BF16（FlashInfer） | 32 × 8 × 16,384 × 2 × 256 B ≈ 2.15 GB | 0.447 ms | 0.495 ms | 约 90% |
| FP8（XQA，vLLM 用的 kernel） | ≈ 1.07 GB | 0.224 ms | 0.255 ms | 约 88% |
| NVFP4（FlashInfer，vLLM 的 4-bit 路径） | 每行 72 B，≈ 0.60 GB | 0.126 ms | 0.669 ms | 约 19% |

（因子 2 指 K 和 V。BF16 和 NVFP4 在同一个作业里计时，XQA 在另一个作业里。）

NVFP4 读的字节不到 BF16 的三分之一，按理应该快三倍以上，实际却更慢。BF16 和 FP8 都跑在接近内存带宽上限的位置，NVFP4 连五分之一都没用到。本文剩下的部分就是讲这些时间去了哪里。

一个完整的 decode 步要把上面的时间乘以层数（Llama-3.1-8B 是 32 层），再加上读权重和其他矩阵乘。在 vLLM 里，同样的 32 × 16K 形状，FP8 每步 12.66 ms，其中 attention 大约是 32 × 0.255 ≈ 8 ms。这也是为什么我们的 kernel 在这个形状上比 XQA 快 1.37×，整步却只快 1.16×（10.94 ms）：attention 只是一步中的一部分，而且我们的方案还多了一次 query 旋转和一次 sink 合并。

## 先检查这三件事

以下来自 H200、vLLM 0.33 上的测量，未特别说明时模型是 Llama-3.1-8B。

1. **在 Hopper 上，vLLM 的 NVFP4 KV cache 比 FP8 慢。** `--kv-cache-dtype nvfp4` 省了显存，但在 batch 8 及以上时 decode 比 FP8 慢 1.4–2.3×，batch 1 时慢约 1.1×。vLLM 的另一个 4-bit 选项 UltraQuant 在 NVIDIA GPU 上会退回 Triton 的 decode kernel，每步比 FP8 慢 1.8–4.4×。
2. **你的 FP8 基线可能不是快的那个。** 用 FlashInfer 加 FP8 KV cache 时，vLLM 只有在访问 NVIDIA artifact 服务器的网络检查通过时，才会用 TensorRT-LLM 的 XQA decode kernel。在代理后面，这个检查可能失败，vLLM 就会不报错地退回 FlashInfer 自己的 decode kernel。在日志里找 `decode_backend=xqa`。
3. **Qwen2 系列的推理模型在 FP8 KV 下可能静默崩坏。** 把第 0 层保留为 BF16（`--kv-cache-dtype-skip-layers 0`，28 层的模型多用 1/28 的 KV 显存），在我们的测试里能把它们救回来。原因很具体：第 0 层的 key 向量带有一个很大的均值，它来自 key 投影的 bias 经过 RoPE 之后的结果，每个张量一个 FP8 缩放因子表示不好它。并不是所有带 key bias 的模型都会崩（R1-Distill-Qwen-14B 和 Qwen2.5-14B 就没有），而且我们从权重算出来的第 0 层统计量也预测不了哪些会崩，所以请在你自己的模型上分别测一下第 0 层用不用 BF16。

## 为什么软件解码 4-bit 在 Hopper 上慢

decode attention 本应是内存瓶颈：把 KV cache 读一遍，每个字节做一点点计算。4-bit cache 读的字节大约是 FP8 的一半，所以应该快将近一倍。问题出在指令发射速率上。

H200 每秒最多发射约 33 万亿条线程指令（132 个 SM × 4 个调度器 × 32 条 lane × 1.98 GHz），而带宽是 4.8 TB/s。所以一个跑满带宽的 kernel，每读一个字节只能花**大约 7 条指令**。H100 和 A100 约为 10，L40S 约为 53。在 A100 或 L40S 上划算的软件 4-bit 解码，到了 H200 上就可能卡在指令发射上：H200 的带宽增长比算力快。

我们用 NVBit 统计了实际执行的指令数（batch 32，16K 上下文）：

![各 kernel 每字节指令数与 H200 预算的对比](/assets/hopper_issue_budget.png)

能看出两个问题，快的 kernel 必须两个都解决：

- **指令太多。** vLLM 的 UltraQuant Triton kernel 每字节约执行 42 条指令，是预算的六倍，主要是整数、位运算、选择操作，外加按字节的加载。FlashInfer 的 NVFP4 decode 和我们自己的第一版 Triton kernel 执行的是预算的两到三倍（多出的整数和位运算、类型转换，Triton 里还有解码后的值在 shared memory 里来回搬运）。
- **在等待。** 即便如此，这些 kernel 也只用到发射能力的 40–52%：它们还卡在串行的加载、解码和矩阵乘上。BitDecoding 的 INT4 Hopper kernel 指令数在预算以内，但 38% 的指令花在 barrier 上的自旋等待，而且把 4 个真实的 query head 补齐到 tensor core 要求的 64 行。在同一个作业里测 11 个形状，它在 batch 4 及以上只用到 22–26% 的带宽，每个形状都比更快的 FP8 kernel（XQA 或 FlashAttention-4）慢 1.12–1.83×。

## 解法长什么样

我们给 NVFP4、MXFP4 和 INT4 cache 写的 decode kernel 做了三个选择，外加一个便宜的位级解码：

1. **加载和计算重叠。** 一个 producer warp 用 TMA（Hopper 的批量拷贝引擎）把 cache 拷进 shared memory 的槽位；两个计算 warpgroup 在下一批页面到达的同时做解码和乘法。
2. **在写入时就排好 cache 的布局。** cache 格式由我们决定，所以写 cache 的 kernel 会重排每一行 K 和每一块 V，让每个线程需要的 tensor core 片段落在连续的 16 字节块里：每个线程每行一次 128-bit 的 shared memory 加载，没有 bank 冲突，也不需要 shuffle。
3. **交换矩阵操作数。** 用 `wgmma.m64n8k16` 计算 S^T = K q^T 和 O^T = V^T P^T，把解码后的 K 和 V^T 放在寄存器操作数里，解码后的值就不用再写回 shared memory；人数很少的 query 组（4 或 8 个 head）放在宽度为 8 的那一维，不用补到 64 行。
4. **用位放置做解码。** 把 E2M1 的指数位和尾数位放到 FP16 的第 9–11 位、符号放到第 15 位，得到的正好是原值乘以 2^-14，次正规数也精确；每 16 个值一个的缩放因子用成对的半精度乘法来乘。

每一步都有用。在一张 H200 上、batch 32、16K 上下文：只做流水线，带宽利用率是峰值的 24%；加上写入时的布局到 35%；解码后的操作数直接来自寄存器到 45%；再加上位级解码到 67%，此时每字节约 6.4 条指令，落在预算之内。

指令数已经在预算内，为什么还到不了 100%？在预算内是必要条件，不是充分条件。batch 8 及以上时，paged kernel 达到峰值带宽的 68–74%，而一个只读 cache 的 kernel 能到 93–95%，所以剩下的差距在解码的工作上，不在加载上。这时读取的字节数和任何一条流水线的吞吐都没有接近上限，而 kernel 中 57% 的指令用来重建和缩放 4-bit 值，每个值都要经过一串相互依赖的整数和半精度运算，才能交给 tensor core。指令延迟和这些依赖链很可能是剩下的瓶颈；我们没能证实，因为集群上拿不到 GPU 的 stall 计数器，也没有进一步优化。把 K 和 V 经过一次便宜的位放置后搬到 FP8 tensor core 上（报告里有介绍），能把这个比例提高到 79–89%。

单看 kernel，在 11 个 batch × 上下文形状上，和 XQA 与 FlashAttention-4 原生 FP8 中更快的那个（记为 1）比：

![11 个形状上 decode kernel 相对最快 FP8 kernel 的加速比，H200](/assets/kv4_kernel_speedup.png)

蓝色是默认版本（1.10–1.48×）。橙色和灰色是另外把 K、或 K 和 V 放到 FP8 tensor core 上算的变体。黄色是 FlashInfer 的 NVFP4 decode，也就是 vLLM `nvfp4` KV cache 背后的 kernel，比最快的 FP8 kernel 慢 1.47–2.62×。

## 在 vLLM 里能得到什么

通过一个 vLLM 0.33 插件，配合一套精度方案（K 去均值、K 旋转、4 个 BF16 sink token、第 0 层用 BF16），和 vLLM 跑在 FlashInfer + XQA decode 上的 FP8 KV cache 对比：（方案的各个部分都不是新的：K 去均值沿用 SageAttention 的 "smooth K"，Hadamard 旋转来自 QuaRot，BF16 sink token 来自 StreamingLLM 和 IntactKV，敏感层保留高精度是常见做法；新的是 kernel）

| | 我们的方案 |
|---|---|
| KV cache 能放的 token 数 | 1.63 倍 |
| decode 每步，Llama-3.1-8B，batch 8 及以上 | 快 1.12–1.64× |
| decode 每步，batch 1 | 持平 |
| decode 每步，Qwen3-32B 和 Qwen2.5-72B | 快 1.04–1.18×（每步的时间主要花在读权重上） |
| 首 token 时间 | 长 1.5–6% |
| 相对 BF16 KV 的精度（五个模型，重复运行） | 95% 置信区间排除了大于约 3.5 个点的损失 |
| 120K token 时的精度（Llama-3.1-8B，多 key 检索） | 比 BF16 KV 低 15 个点（vLLM 默认的 FP8 路径：低 13 个点） |
| 单看 decode kernel，11 个形状 | 比 XQA 和 FlashAttention-4 原生 FP8 中更快的那个还快 1.10–1.48× |

![vLLM 0.33 中 decode 每步耗时：FP8、vLLM NVFP4 和我们的方案，Llama-3.1-8B，H200](/assets/kv4_vllm_decode_step.png)

vLLM 里 Llama-3.1-8B 在一张 H200 上 decode 每步的耗时；柱上标的是我们相对 FP8 的加速比。vLLM 自带的 NVFP4 cache（灰色）在 batch 32 及以上大约要 FP8 的两倍时间。

**有负载时的服务能力：两个不同的数字。** 更大的 cache 在流量突增时最有用。从空 cache 开始，一张 H200 在 600 秒的突发里承受的推理类请求流（1K 输入、8K 输出 token）速率，是 FP8 的 1.23–1.32×（Llama-3.1-8B）、1.45–1.80×（Qwen3-32B）和 1.67–2.20×（Qwen2.5-72B）；在较高的速率下，FP8 的 cache 被占满、请求被抢占，而我们在 Llama-3.1-8B 上的 cache 占用始终不超过 81%。这些结果大多数点只有一个 seed。一张 GPU 能不能*持续*承受更高的速率，是另一个问题，我们没有得出定论。一个事先固定规则的稳态测试，在三个模型的计划速率上都没有显示出增益；这些计划速率取自突发测试的结果，结果对我们的配置来说定得太高了。看到结果后补测的速率给出的持续增益下界，在 Qwen3-32B 上约 1.31×，在 Qwen2.5-72B 上约 1.14×，在 Llama-3.1-8B 上的区间包含"没有增益"；因为这些速率是看过数据后选的，而且大多只有一个 seed，报告不声称有持续增益。如果你的流量是突发型的，第一个数字才是相关的；如果是平稳流量，请在自己的负载上实测。

不适用的场景：batch 1 的延迟，以及输入长、输出短的请求流，那时瓶颈是 prefill 而不是 cache。另外，在没有针对长上下文训练过的模型上，很长的上下文会损失精度：Llama-3.1-8B 在 120K token 时，我们的 cache 比 BF16 KV 低 15 个点。离线测试中，同样的题目上只做 FP8 存储只掉 3 个点，我们的 cache 掉 10 个点，所以在这个长度上，4-bit cache 会带来 FP8 存储没有的精度损失；在针对长上下文训练过的 Llama-3-8B-ProLong-512k 上，它和 BF16 的差距在 1.5 个点以内。

## 试一试

在 H100 或 H200 上的 vLLM 0.33.0 环境里：

```bash
git clone https://github.com/thomaszhang2661/kv4-hopper && cd kv4-hopper
pip install --no-deps -e integrations/vllm_plugin
export PYTHONPATH=$PWD:$PWD/integrations/vllm_plugin TORCH_CUDA_ARCH_LIST=9.0a
export KV4_VLLM=1 KV4_CALIB=results/calib/Llama-3.1-8B.pt KV4_FORMAT=nvfp4 KV4_KMEAN=1 KV4_SINKS=1 KV4_BOUNDARY=0
vllm serve meta-llama/Llama-3.1-8B --kv-cache-dtype ultraquant_4bit --block-size 64
```

报告中十个模型的校准文件在 `results/calib/`；其他模型可以用 `bench/calib_kv.py` 生成。想在自己的 GPU 上和 FP8 对比，`bench/vllm_forward_matrix.py` 会在同一个进程里给两种配置的纯 decode 步计时。

代码：[github.com/thomaszhang2661/kv4-hopper](https://github.com/thomaszhang2661/kv4-hopper) · 报告：[arXiv:2611.30027v2](https://arxiv.org/abs/2611.30027v2)

上游：decode kernel 已在 FlashInfer 提交 PR [#10152](https://github.com/flashinfer-ai/flashinfer/pull/10152)，vLLM 侧的接入方案见 RFC [#70766](https://github.com/vllm-project/vllm/issues/70766)。

## 局限

在没有针对长上下文训练过的模型上，长上下文会损失精度（见上）。只支持 head 维度 128、每个 KV head 最多 8 个 query head；不支持 MLA 模型、滑动窗口层和投机解码；vLLM 插件绑定 vLLM 0.33。kernel 和 vLLM 的数字都来自 H200；kernel 在 H100 上也能跑。在硬件支持 FP4 转换的 Blackwell 上，我们预计软件解包和原生 FP4 在小 batch 时 decode 差距不大，而在大 batch 和 prefill 时原生路径会胜出，但我们没有测过。
