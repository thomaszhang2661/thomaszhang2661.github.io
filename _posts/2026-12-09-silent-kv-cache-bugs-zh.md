---
layout: post
title: "缓存命中，答案却错了：vLLM、SGLang 和 LMCache 里不报错的 KV cache bug，以及一个便宜的自查办法"
date: 2026-12-09
lang: zh-CN
description: "在当前版本上复现的七个案例：服务端报告缓存命中，返回的却是乱码，日志里什么都没有。它们分两类，常规评测根本走不到它们所在的代码，而把同一个藏了数字的 prompt 问两遍，七个全能抓到。"
tags: [kv-cache, vllm, sglang, lmcache, testing]
---

[English version](/2026/12/09/silent-kv-cache-bugs/)

前缀缓存、KV offload 层和共享的 KV 存储，承诺的是同一件事：这段前缀以前算过，就把存下来的 KV 拿回来，不用再算一遍。这件事出错的时候，什么都不会崩。服务端记一次缓存命中，返回一个格式完好的答案，而答案是乱码。在一次 SGLang 测试里，prompt 要的是编号 `935349`，拿回来的是：

```
非浮動
存在於的一個矩彌56000
```

过去一个月，我在 vLLM、SGLang 和 LMCache 的当前版本上复现了七个这样的案例。大多数之前已经有人报告过（出处见文末）；我补充的是在当前版本上的端到端复现、对修复方案的验证，以及一个能抓到全部七个的测试。状态截至 2026-12-09。

## 七个案例

每次测试用一块 GPU（L40S 或 H200）、小模型、贪心解码。“答对”指 KV 从缓存取回后，仍然给出正确答案的 prompt 数。

**缓存替另一个模型作答。** 写入和读取之间，某个会改变 KV 字节的东西变了，而缓存的键里没有它。

| 引擎和缓存 | 写入和读取之间变了什么 | 变化后的缓存命中 | 答对 | 修复 |
|---|---|---|---|---|
| SGLang 1.0.0，HiCache 文件存储 | 在线更新权重，`flush_cache=True` | 1927 个 token 中命中 1920 | 0/16 | [#56127](https://github.com/sgl-project/sglang/pull/56127)（未合入）：未命中，16/16 |
| SGLang 1.0.0，HiCache 文件存储 | 同一路径下换成新权重，再重启 | 1927 个 token 中命中 1920 | 0/16 | 暂无；#56127 不覆盖这种情况 |
| vLLM 0.34.0，OffloadingConnector 文件系统层 | 同一路径下换成新权重，`--revision` 改了，重启 | 约 1000 个 token 中命中 960，32/32 个 prompt | 0/32 | [#56331](https://github.com/vllm-project/vllm/pull/56331) 提出了修复（未合入） |
| LMCache 0.5.8（MP 模式，FS L2）+ vLLM 0.33.0 | KV dtype 从 `fp8_per_token_head` 换成 `int8_per_token_head`，重启 | 从 L2 读到 768 个 token | 0/4 † | [#6701](https://github.com/LMCache/LMCache/pull/6701)（已合入）；它的一个早期版本：未命中，4/4 |
| LMCache 0.5.9（raw-block L2）+ vLLM 0.33.0 | KV dtype 从 `fp8` 换成 `bf16`，重启 | 从 L2 读到 768 个 token，32/32 个 prompt | 0/32 | [#7228](https://github.com/LMCache/LMCache/pull/7228)（已合入）：未命中，31/32 ‡ |

**缓存没错，读取路径错了。** 存下来的 KV 是对的，但只有 KV 来自缓存时才会走的那段代码处理错了。

| 引擎和缓存 | 什么时候发生 | 答对 | 修复 |
|---|---|---|---|
| vLLM main（e87d41c0c），TurboQuant KV cache；UltraQuant 有同样的判断 | 带缓存前缀的请求，或一个续写分块，和一个更长的新 prompt 在同一步里调度 | 2/8（缓存前缀），0/8（续写分块） | [#67789](https://github.com/vllm-project/vllm/pull/67789)（未合入）：8/8 |
| vLLM 0.34.0，OffloadingConnector CPU 层，Qwen3.5-0.8B（vLLM 用 Mamba 那套代码跑它的循环层） | 用同步加载（`sync_load_budget_bytes` 1 GiB）从 CPU 层取回 KV；约 1928 个 token 中命中 1728 | 0/32（异步加载：32/32） | [#72696](https://github.com/vllm-project/vllm/pull/72696)（已合入）和 [#70633](https://github.com/vllm-project/vllm/pull/70633)（未合入）：各自 32/32 |

每个案例都有对照组，对照组的答案都没丢：要么同样的步骤但什么都不改，要么清空缓存后再问同样的 prompt（16/16、16/16、vLLM 同版本重启 32 个里对 31 个、4/4、32/32）。

† 4 个 1000 token 的 prompt，Qwen3-0.6B，和不用 LMCache 的一次运行比较输出。反方向是 4/4 输出 `locklock...`，logprob 为 NaN。
‡ 没答对的那一个，模型在完全不用缓存时也答错。

## 第一类：缓存替另一个模型作答

缓存的键必须包含所有会改变字节的东西：权重、版本、KV dtype。前五个案例各漏了其中一个。有三个细节让它比听起来更糟。

**大小相同的页能通过所有大小检查。** `fp8_per_token_head` 和 `int8_per_token_head` 的页大小相同，fp16 和 bf16 的页也一样。vLLM 0.33 甚至把 `fp8`、`fp8_e4m3` 和 `fp8_e5m2` 都分配成形状相同的 `torch.uint8`，所以用 torch dtype 构造的键也分不出这三个。合入的 LMCache 修复改用 vLLM 的 dtype 字符串做键。

**大小不同时，可能比答错还糟。** fp8 的页只有 bf16 的一半大。在未打补丁的 LMCache 0.5.9 和 raw-block 层上，bf16 引擎会读进 fp8 的页，以及它后面没写过的另一半。对这些 prompt 发 `logprobs` 请求会返回 HTTP 400（"Out of range float values are not JSON compliant"），因为 logits 已经不是有限值了。vLLM 和 LMCache 什么都不记。

**权重变化小的时候，问题会藏起来。** 在 SGLang 里，把 Qwen2.5-1.5B 更新成 Qwen2.5-1.5B-Instruct，旧页照样被读回来（1927 个 token 中命中 1920），但 16 个短答案一个都没变。旧 KV 每次都被复用；看不看得出来，取决于权重变了多少。这对强化学习很重要：如果 rollout 循环在每轮之间刷新权重，又开着 HiCache 存储，生成用的就是旧权重的 KV 混着新权重，而一次微调步改动权重的幅度，比我测试用的这对模型小得多。

## 第二类：读取路径错了

TurboQuant 的 prefill（以及照搬它的 UltraQuant）在 `max_query_len == max_seq_len` 时走快速路径。这个判断本意是“这一步里没有请求带缓存上下文”。一个带缓存的请求和一个更长的新 prompt 一起调度，就会打破它：新 prompt 的 query 长度等于序列长度，它们又是这一步的最大值，于是快速路径被触发，另一个请求的缓存 token 被丢掉。我在 H200、vLLM 0.33.0 上的复现里，prompt 以 "the secret code is" 结尾，答案应该是 " 4721."；单独跑是对的，和一个更长的 prompt 一起跑就变成 " the secret code. Line 0:"，TurboQuant 和 UltraQuant 都一样。

Mamba 那个案例是顺序问题。#70633 让同步 KV 加载在 Mamba 状态预拷贝之前开始；#72696 作为临时防护已经合入，对 Mamba 模型关闭同步加载。

## 为什么常规评测看不到

精度评测把每个 prompt 发一次，发给一个新启动的服务。前缀缓存是空的，没有东西被 offload，没人重启服务或者更新权重，每个请求的 KV 都在用它的那一步里现算。七条路径一条都走不到。对 TurboQuant 和 UltraQuant 来说更严格：在一步内完成 prefill 的请求，注意力用的是这一步原始的 K 和 V，所以每个请求只打分一段文本的评测，根本不会读量化后的 cache。为 vLLM CI 提议的 logprob 漂移评测（[#69042](https://github.com/vllm-project/vllm/pull/69042)）现在把这一点写进了它的局限。

## 自查办法：问两遍

抓到上面每一个案例的，都是同一个藏了数字的 prompt，新算的问一次，从缓存取的再问一次。

1. 准备 16 到 32 个 1–2K token 的 prompt，每个中间藏一个不同的 6 位或 7 位编号，结尾写 "The secret code is "。在半句话处结尾是 Theodore-Liu 在 #70274 里的建议：这样读缓存的那一步就必须自己生成第一个数字。
2. 在空缓存上把每个 prompt 问一遍，贪心解码。这是参考答案，也告诉你模型在不用缓存时能找到哪些编号。
3. 让 KV 走你要测的那条路径回来：缓存前缀和一个更长的新 prompt 同一步调度；续写分块；被挤到 offload 层再取回；在同一份存储上重启；更新权重或换版本。
4. 再问一遍，同一次运行里带上新 prompt 作为对照，并看缓存命中计数。
5. 什么都没改：编号必须答对。权重、版本或 dtype 改了：正确的结果是未命中，所以应该看到 0 个缓存 token，而且答案正确。

跑的过程中学到的三点：

- **确认路径真的走到了。** 缓存 token 为 0 时的“通过”什么也没测。每次都看缓存命中计数。
- **固定调度。** 在 vLLM 的多进程引擎里，两个请求有时被分到不同的步里，TurboQuant 的 bug 就不出现了；用 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 加一次 `generate()` 调用就能稳定复现。
- **比编号，不比 logprob。** 答案要么是那个编号，要么不是；参考运行告诉你模型自己能答对哪些 prompt。不需要争论阈值定多少。

在 vLLM 里，同一步调度的那个版本已经提成了端到端测试（[#70274](https://github.com/vllm-project/vllm/pull/70274)）：在 main 上用 TurboQuant 会丢 6/8 和 8/8 的编号，加上 #67789 后通过。其他路径需要重启或更新权重，比较难放进 CI，目前还是脚本，需要的话我可以分享。

## 出处

原始报告和修复都是别人的工作。

- SGLang：更新权重的情况是 glaziermag 提的 [#26792](https://github.com/sgl-project/sglang/issues/26792)，我用 v1.0.0 的数据重新提为 [#56109](https://github.com/sgl-project/sglang/issues/56109)；修复 #56127 来自 Kylinny。重启的变体最早由 glaziermag 在 [#24758](https://github.com/sgl-project/sglang/issues/24758) 报告。
- vLLM：换版本的情况是 mindungil 提的 [#49261](https://github.com/vllm-project/vllm/issues/49261)，JiataiWang 在 #56331 提出修复。TurboQuant 的 bug 是 GreatGIF 提的 [#46460](https://github.com/vllm-project/vllm/issues/46460)，bhoomit 在 #67789 修复；我证明了 UltraQuant 也有同样的判断。Mamba 的两个修复 #70633 和 #72696 来自 linxiLIFE。
- LMCache：模型 dtype 的情况是 raghavyadav01 提的 [#6682](https://github.com/LMCache/LMCache/issues/6682)，Lumea-art 在 #6701 修复；我把它扩展到 KV dtype，并测试了修复的一个早期版本。#7228 来自 IsNot-10。

## 局限

小模型（0.5B 到 8B）、单块 GPU、表里写明的版本。我把修复打到发布版本上，用自己的脚本重跑；没有跑这些项目自己的测试套件。状态截至 2026-12-09。
