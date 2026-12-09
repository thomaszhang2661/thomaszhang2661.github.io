---
layout: post
title: "Cache hit, wrong answer: silent KV-cache bugs in vLLM, SGLang and LMCache, and a cheap check that catches them"
date: 2026-12-09
description: "Seven cases on current releases where the server reports a cache hit and returns garbage, with nothing in the logs. Two shapes explain them, a standard eval never runs the code they live in, and one needle prompt asked twice catches all of them."
tags: [kv-cache, vllm, sglang, lmcache, testing]
---

[中文版](/2026/12/09/silent-kv-cache-bugs-zh/)

Prefix caching, KV offload tiers and shared KV storage all make the same promise: if this prefix was computed
before, you get the stored KV back instead of computing it again. When that goes wrong, nothing crashes. The server
logs a cache hit, returns a well-formed answer, and the answer is garbage. In one SGLang run the prompt asked for the
code `935349` and got back:

```
非浮動
存在於的一個矩彌56000
```

Over the past month I reproduced seven cases like this on current releases of vLLM, SGLang and LMCache. Most had been
reported before (credits at the end); what I added was end-to-end reproductions on current releases, checks of the
proposed fixes, and one test that catches all seven. Status is as of 2026-12-09.

## Seven cases

One GPU per run (an L40S or an H200), small models, greedy decoding. "Kept" counts the prompts that still give the
right answer after their KV comes back from the cache.

**The cache answers for a different model.** Something that changes the KV bytes changed between the write and the
read, and the cache key did not include it.

| Engine and cache | What changed between write and read | Cache hit after the change | Kept | Fix |
|---|---|---|---|---|
| SGLang 1.0.0, HiCache file storage | online weight update with `flush_cache=True` | 1920 of 1927 tokens | 0/16 | [#56127](https://github.com/sgl-project/sglang/pull/56127) (open): a miss, 16/16 |
| SGLang 1.0.0, HiCache file storage | new weights behind the same path, then a restart | 1920 of 1927 tokens | 0/16 | none yet; #56127 does not cover it |
| vLLM 0.34.0, OffloadingConnector, filesystem tier | new weights behind one path, `--revision` bumped, restart | 960 of ~1000 tokens, 32/32 prompts | 0/32 | proposed in [#56331](https://github.com/vllm-project/vllm/pull/56331) (open) |
| LMCache 0.5.8 (MP mode, FS L2) + vLLM 0.33.0 | KV dtype `fp8_per_token_head` → `int8_per_token_head`, restart | 768 tokens from L2 | 0/4 † | [#6701](https://github.com/LMCache/LMCache/pull/6701) (merged); an earlier version of it: a miss, 4/4 |
| LMCache 0.5.9 (raw-block L2) + vLLM 0.33.0 | KV dtype `fp8` → `bf16`, restart | 768 tokens from L2, 32/32 prompts | 0/32 | [#7228](https://github.com/LMCache/LMCache/pull/7228) (merged): a miss, 31/32 ‡ |

**The cache is right, the read path is wrong.** The stored KV is correct, but code that only runs when KV comes from
the cache mishandles it.

| Engine and cache | When it happens | Kept | Fix |
|---|---|---|---|
| vLLM main (e87d41c0c), TurboQuant KV cache; UltraQuant has the same check | a request with a cached prefix, or a continuation chunk, shares a step with a longer fresh prompt | 2/8 (cached prefix), 0/8 (continuation chunk) | [#67789](https://github.com/vllm-project/vllm/pull/67789) (open): 8/8 |
| vLLM 0.34.0, OffloadingConnector CPU tier, Qwen3.5-0.8B (vLLM runs its recurrent layers through the Mamba code) | KV reloaded from the CPU tier with synchronous loads (`sync_load_budget_bytes` 1 GiB); 1728 of ~1928 tokens hit | 0/32 (asynchronous loads: 32/32) | [#72696](https://github.com/vllm-project/vllm/pull/72696) (merged) and [#70633](https://github.com/vllm-project/vllm/pull/70633) (open): 32/32 each |

In every case a control keeps the answers: the same steps with nothing changed, or the same prompts after clearing
the cache (16/16, 16/16, 31 of 32 for vLLM's same-revision restart, 4/4, 32/32).

† Four prompts of 1,000 tokens, Qwen3-0.6B, compared with a run without LMCache. The reverse direction gives
`locklock...` on 4/4 with NaN logprobs.
‡ The one prompt not kept is one the model also gets wrong with no cache at all.

## The first shape: the cache answers for a different model

A cache key has to include everything that changes the bytes: the weights, the revision, the KV dtype. Each of the
first five cases leaves one of them out. Three details make it worse than it sounds.

**Pages of the same size pass every size check.** `fp8_per_token_head` and `int8_per_token_head` pages have the same
size, and so do fp16 and bf16 pages. vLLM 0.33 even allocates `fp8`, `fp8_e4m3` and `fp8_e5m2` all as `torch.uint8`
with the same shapes, so a key built from the torch dtype could not tell those three apart either. The merged LMCache
fix keys on vLLM's dtype string instead.

**When the sizes differ, it can be worse than a wrong answer.** An fp8 page is half the size of a bf16 page. On
unpatched LMCache 0.5.9 with the raw-block tier, the bf16 engine reads the fp8 page and the unwritten half after it. A
`logprobs` request on those prompts fails with HTTP 400 ("Out of range float values are not JSON compliant"), because
the logits are no longer finite. vLLM and LMCache log nothing.

**A small weight change can hide it.** In SGLang, updating Qwen2.5-1.5B to Qwen2.5-1.5B-Instruct reloaded the old
pages just the same (1920 of 1927 tokens), but changed none of the 16 short answers. The stale KV is reused every time;
whether you see it depends on how far the weights moved. That matters for RL: a rollout loop that refreshes weights
between rounds with HiCache storage on generates from a mix of old-weight KV and new weights, and a fine-tuning step
moves the weights much less than my test pair did.

## The second shape: the read path is wrong

TurboQuant's prefill (and UltraQuant's, which copies it) takes a fast path when `max_query_len == max_seq_len`. The
test is meant to say "no request in this step has cached context". A cached request batched with a longer fresh
prompt breaks it: the fresh prompt's query and sequence lengths are equal, they are the step's maximum, and the fast
path runs and drops the cached tokens of the other request. In my H200 repro on vLLM 0.33.0 the prompt ends "the secret
code is" and the answer should be " 4721."; alone it is, batched with a longer prompt it is " the secret code. Line
0:", for TurboQuant and UltraQuant alike.

The Mamba case is about ordering. #70633 starts synchronous KV loads before the Mamba state pre-copy; #72696, merged as
a short-term guard, turns synchronous loads off for Mamba models.

## Why a standard eval never sees these

An accuracy eval sends each prompt once, to a fresh server. The prefix cache is cold, nothing is offloaded, nobody
restarts the server or updates the weights, and every request's KV is computed in the step that uses it. None of the
seven paths runs. For TurboQuant and UltraQuant it is stricter still: a request prefilled in one step is attended over
the step's raw K and V, so an eval that scores one passage per request never reads the quantized cache at all. The
logprob drift eval proposed for vLLM CI ([#69042](https://github.com/vllm-project/vllm/pull/69042)) now lists this
among its limits.

## The check: ask twice

The test that caught every case above is a needle prompt, asked once fresh and once from the cache.

1. Build 16–32 prompts of 1–2K tokens, each with a different 6- or 7-digit code in the middle, ending with "The
   secret code is ". Ending mid-sentence was Theodore-Liu's suggestion in #70274: the step that reads the cache then
   has to produce the first digit itself.
2. Ask each prompt once on a fresh cache, greedy. That is the reference, and it tells you which codes the model
   finds without any cache.
3. Send the KV back through the path you want to test: a cached prefix in the same step as a longer fresh prompt; a
   continuation chunk; eviction to an offload tier and back; a restart on the same storage; a weight update or a new
   revision.
4. Ask again, with fresh prompts in the same run as a control, and read the cache-hit counter.
5. Nothing changed: the codes must come back. Weights, revision or dtype changed: the right result is a miss, so
   expect zero cached tokens and correct answers.

Three things I learned while running it:

- **Check that the path ran.** A pass with zero cached tokens tested nothing. Read the cache-hit counter every time.
- **Pin the schedule.** With vLLM's multiprocess engine the two requests sometimes land in different steps and the
  TurboQuant bug disappears; `VLLM_ENABLE_V1_MULTIPROCESSING=0` and one `generate()` call made it deterministic.
- **Compare codes, not logprobs.** The answer is the code or it is not, and the reference run tells you which prompts
  the model gets right on its own. There is no threshold to argue about.

In vLLM the co-scheduled version is proposed as an end-to-end test
([#70274](https://github.com/vllm-project/vllm/pull/70274)): with TurboQuant on main it loses 6/8 and 8/8 codes, and it
passes with #67789. The other paths need a restart or a weight update, which is harder to fit into CI; for now they
are scripts, and I am happy to share them.

## Credits

The original reports and the fixes are other people's work.

- SGLang: the weight-update case was [#26792](https://github.com/sgl-project/sglang/issues/26792) by glaziermag, which I re-filed
  with v1.0.0 numbers as [#56109](https://github.com/sgl-project/sglang/issues/56109); the fix #56127 is by Kylinny.
  The restart variant was first reported in [#24758](https://github.com/sgl-project/sglang/issues/24758), also by
  glaziermag.
- vLLM: the revision case is [#49261](https://github.com/vllm-project/vllm/issues/49261) by mindungil, with a fix
  proposed by JiataiWang in #56331. The TurboQuant bug is [#46460](https://github.com/vllm-project/vllm/issues/46460) by
  GreatGIF, fixed in #67789 by bhoomit; I showed that UltraQuant has the same check. The Mamba fixes #70633 and #72696 are by
  linxiLIFE.
- LMCache: the model-dtype case is [#6682](https://github.com/LMCache/LMCache/issues/6682) by raghavyadav01, fixed in
  #6701 by Lumea-art; I extended it to the KV dtype and tested an earlier version of the fix. #7228 is by IsNot-10.

## Limits

Small models (0.5B to 8B) on one GPU, and the releases named in the tables. I applied the fixes to release builds and
reran my own scripts; I did not run the projects' test suites. Statuses are as of 2026-12-09.
