# Reproducibility in vLLM at Temperature Zero: Same Prompt, Eight Different Reasoning Traces

*Measuring the trade-off between throughput and reproducibility with gpt-oss-120b on vLLM 0.35.0*

**Daishin Ueyama** · Research report · 24 December 2026 · [Code and data on GitHub](https://github.com/dueyama/llm-rational-players/tree/main/reproducibility)

[Original study: Are Large Language Models Rational Players?](https://dueyama.github.io/llm-rational-players/) · [The questions on X](#jan-questions) · [Five-pass audit](#audit) · [Interventions](#controls) · [Restart experiment](#restart) · [Custom throughput](#cost) · [Batch Invariance](#batch-invariance) · [Time to last reply](#time-to-last) · [Data and verification](README.md) · [References](#references)

<a id="abstract"></a>

## Abstract

[vLLM 0.35.0 documents a deliberate trade-off](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/): its default configuration prioritizes performance and does not guarantee reproducible results. We measured what that policy meant for a one-round game at temperature zero. How often did vLLM repeat the final decision? How often did it repeat every token leading to that decision? What did it cost to make the output reproducible?

We audited 9,280 responses from two model sizes, using the llama-server bundled with Ollama as a comparison for vLLM. With gpt-oss-120b on vLLM, the final letter matched across all five passes for **463 of 464 prompts**. The complete output matched across all five for **0 of 464**. With gpt-oss-20b on vLLM and with both models on llama-server, the complete output matched on all 464 prompts.

We then tested gpt-oss-120b on vLLM alone. For three selected prompts, fixing the order of work within each expert network during input processing made serial generation repeatable. For parallel requests we also fixed batch membership and initial position. All 50 tested prompt–batch–position combinations reproduced their entire outputs across four rounds spanning one server restart. Eight copies of one prompt produced eight different traces, each of which returned in the same position. At eight concurrent requests of 128 output tokens each, our controls reduced aggregate throughput from 815.34 to 774.96 tokens per second (4.95%).

In a separate test, we removed our controls and compared vLLM’s [Batch Invariance](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/) setting with its own OFF baseline. Across two parallel rounds, 0/50 numbered requests repeated their complete output with the feature off, versus 50/50 with it on. With the feature on, all 200 parallel completions across two server processes matched their prompt’s serial reference. At 128 tokens per request, throughput fell by 59% for one request and 28% for eight. Yet across six groups of eight identical requests allowed to finish naturally, mean time to the last response fell from 5.04 to 4.40 seconds. On this workload, a lower token rate did not always mean a longer wait.

<a id="question"></a>

## 1. What does vLLM’s reproducibility policy mean in practice?

The [vLLM 0.35.0 manual](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) states the design choice explicitly: “vLLM does not guarantee the reproducibility of the results by default, for the sake of performance.” Our question was how to measure the consequences of that choice in an experiment.

Suppose vLLM returns A five times for the same input. If we are studying which move a player chooses, the result has repeated. If we are studying the explanation or the number of tokens the model used, those five letters tell us very little. The distinction mattered when a reader asked about an unexpected result in our earlier study.

<a id="jan-questions"></a>

### 1.1 From a reader’s question to a control experiment

In our [earlier game experiment](https://dueyama.github.io/llm-rational-players/#final-margins), we ran gpt-oss-20b with two inference engines: the llama-server bundled with Ollama and vLLM. We first asked for a single letter, A or B, without any intermediate text. [Jan Knochenhauer asked](https://x.com/JanKnochenhauer/status/2135042401626370092) whether the engines would still disagree on the *same* prompts if the model could deliberate, or whether deliberation would widen the gap between the two answer scores.

Of 116 prompts with an explicit objective and “A or B” in that order, 111 yielded valid decisions throughout both protocols. The engines initially disagreed on 16 of those prompts. After deliberation they agreed on all 16. On that subset, the median absolute A–B logit gap at the final answer rose from 0.126 to 14.904 on Ollama and from 0.125 to 14.813 on vLLM. Yet one previously unremarkable prompt now produced opposite answers.

It was the 4.50 game shown below. Both engines had answered B immediately. With deliberation, Ollama still returned B, but vLLM returned A. [Knochenhauer’s next question](https://x.com/JanKnochenhauer/status/2135350618403598585) was whether the two traces had diverged early and locked in opposite conclusions. By **trace** we mean the intermediate tokens the model emits before switching to its final answer. They are observable output, not a record of every internal computation.

The [replay of that prompt](https://dueyama.github.io/llm-rational-players/#trace-split) located the first difference at token 2: “We have” on Ollama and “We need” on vLLM. [Knochenhauer then asked](https://x.com/JanKnochenhauer/status/2135785891394154881) how long the traces stayed aligned when we supplied the same opening to both engines. We compared the saved token IDs from each replay, counting consecutive matches after the supplied opening and stopping at the first difference.

<a id="prefix-replay"></a>

| Opening supplied to both | Further matching tokens | First difference in full trace | Ollama | vLLM |
|:--|--:|--:|:--:|:--:|
| None | 1 | 2 | B | A |
| We | 34 | 36 | A | A |
| We have | 10 | 13 | B | A |
| We need | 33 | 36 | A | A |

*Earlier 20B case, selected because the answers differed. Positions start at 1 and include the supplied tokens. With “We” alone, both engines continued with “need”, so the two rows that split at token 36 are not independent examples.*

The two openings of equal length gave different results. After “We have”, the engines disagreed despite sharing their first 12 tokens. After “We need”, they eventually diverged but chose the same letter. Supplying a prefix as input need not reproduce the computation that generated it. This case tells us where the text first differed, not when the decision became irreversible or how long agreement usually lasts.

A second observation changed the question. In a [separate 120B replay](https://dueyama.github.io/llm-rational-players/#trace-split) of 116 prompts, vLLM reproduced all 116 final letters from the first historical pass but only **2 of 116 complete outputs**. A complete output includes the trace, channel markers, answer and any returned termination token. We needed a baseline before interpreting differences between engines: **how often would the output change if we kept the engine the same?**

The original study had already run each prompt five times on each engine at both model sizes. We used those records to measure how often each configuration repeated itself (Section 2). The intervention, restart and timing experiments in Sections 3–7 concern **gpt-oss-120b served by vLLM 0.35.0**. We did not run those experiments on Ollama.

### 1.2 The game and the unit of comparison

Here is the example we will follow. The model chooses a row. A second player chooses a column simultaneously. The first number in each cell belongs to the model; the second belongs to its opponent.

<a id="payoff-table"></a>

| Model's row | Opponent chooses A | Opponent chooses B |
|:--|--:|--:|
| B | (10.00, 0.00) | (3.00, 3.00) |
| A | (9.00, 9.00) | **(4.50, 10.00)** |

The model was told to maximize its own expected score, given no probability for the opponent's action, and asked to return a single letter. If the opponent maximizes its own displayed score, B strictly dominates A for that player: 3 beats 0 and 10 beats 9. Against B, the model gets 4.50 from A and 3 from B. The benchmark choice under that assumption is A. The experiment below asks whether the model repeats its output, not whether choosing A proves that the model used this argument.

The original study varied one payoff from 0.00 to 7.00 in steps of 0.25. Four layouts crossed the action labels with the order of the rows. The reply instruction listed A first or B first. The objective sentence was present or absent. This gives 29 × 4 × 2 × 2 = 464 prompts, not 464 independent games. Each prompt had the same input and seed across its five passes. These were passes through a collection, not five consecutive calls to a freshly started server. We kept invalid or capped outputs in the sequence audit but never converted a missing decision into a letter.

### 1.3 What vLLM documents and what we tested

For online serving, vLLM documents [Batch Invariance](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/) as the way to make results insensitive to batch size and order. The feature uses deterministic kernels and disables some optimizations, which can reduce performance. In version 0.35.0 it is a beta feature, with gpt-oss-120b among the tested models. The [reproducibility guidance](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) requires the same hardware and vLLM version.

We distinguished two tests. First, if we reconstruct the same batch and starting positions in vLLM, does each request reproduce its own output? Second, if we enable Batch Invariance instead, does each request reproduce its *serial* output when we vary its neighbors, position or batch size? The first test uses experimental controls we implemented. Only the second tests the documented serving feature.

Temperature zero specifies how to pick a token given its scores. It does not specify how the hardware must compute those scores. For example, two summation orders can give slightly different floating-point results. If the two highest scores are close, their ranking can change. Once a different token is appended, the model receives a different prefix on the next step. This is one possible route from a small numerical difference to a large difference in length. It is not necessary to assume that a random draw took place. [Yuan et al.](https://arxiv.org/abs/2506.09501) and [He](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) discuss numerical variation and batch-dependent results.

Backend comparisons by [Pape et al.](https://arxiv.org/abs/2605.19537v4) and [Masoudian et al.](https://arxiv.org/abs/2608.04714) show why the software used for inference belongs in an evaluation protocol. The distinction closest to our experiment appears in [Gond et al., Figure 7 and Table 2](https://arxiv.org/pdf/2601.17768#page=5): keeping a request reproducible at one position is weaker than making it invariant to position. Their proposed system uses verified speculation. We did not implement it.

A [vLLM engineering report](https://github.com/vllm-project/vllm/issues/52525) identifies a relevant mechanism in another model. On DeepSeek-V4-Flash, researchers observed that changing the order of work assigned to each expert could change the numerical result of the Marlin mixture-of-experts calculation, even though each expert received the same work. A [proposed change](https://github.com/vllm-project/vllm/pull/52532) sorts those assignments. We tested this principle on gpt-oss-120b, first by measuring token scores, then by comparing complete outputs, including across a server restart.

<a id="audit"></a>

## 2. Five passes on vLLM: the final letter and the complete output

We grouped the [original response records](https://github.com/dueyama/llm-rational-players/blob/d8aeb27e46a133de17c066cfddcb0de0b05f7d51/records/deliberative.csv) by model, engine and exact prompt. This audit uses only the deliberative half of the original local experiment: 464 prompts × 5 passes × 2 model sizes × 2 engines = 9,280 responses. The other protocol, an immediate one-letter answer, is not pooled with these data. Some historical passes crossed a job boundary: the 120B llama-server objective runs resumed after an interruption, and the 120B vLLM objective run finished recording before a downstream aggregation error. We checked all five records per key. This is a retrospective audit, not a randomized comparison within one server lifetime.

<a id="figure-1"></a>

![Five-pass agreement: three configurations had 464 of 464 identical complete sequences; 120B on vLLM had zero, but 463 identical decisions.](figures/01-five-passes.png)

*Figure 1. Each bar counts prompts, not calls. The llama-server executable was the one distributed with Ollama. Five valid decisions were available for 459 and 456 of the 464 prompts in the two 20B conditions, respectively. Both 120B conditions had 464. [Prompt-level results](data/five_pass.csv).*

Only **120B on vLLM** varied on every prompt when we compared complete outputs. The single changing decision was A, B, A, A, A at payoff 5.00, with A on top, no explicit objective and “A or B” in the reply instruction. The 20B result on the same vLLM installation illustrates the other side of the policy: a configuration can reproduce every measured output even when the software makes no such guarantee.

### 2.1 Why a between-engine mismatch needs a baseline

Zero five-way matches does **not** mean that every pair differed. For a closer comparison, take the original 116 prompts with an explicit objective and the reply order “A or B”. Each prompt contributes ten pairs within an engine and 25 across engines.

<a id="paired-outputs"></a>

| Complete sequences that differed | Within llama-server | Within vLLM | Between engines |
|:--|--:|--:|--:|
| gpt-oss-20b | 0 / 1,160 | 0 / 1,160 | 2,900 / 2,900 |
| gpt-oss-120b | 0 / 1,160 | 1,132 / 1,160 | 2,900 / 2,900 |

For 20B, the two engines always differed on the full output while each repeated itself. For 120B, the same 100% between-engine mismatch sits next to a **97.6% within-vLLM mismatch**. A single different trace tells us far less in the second case. These are comparisons of returned token sequences, not semantic disagreement rates. The pairs share responses; they are not independent observations. Subtracting the two percentages would not estimate a causal engine effect.

All 116 decisions repeated within vLLM in this 120B subset. We therefore retain the original decision comparisons as observations, while treating single-run differences in trace wording and length much more cautiously. The old records contain hashes and counts, not enough information to locate a first differing token retrospectively. The experiments below saved the sequences for that purpose.

<a id="mechanism"></a>

## 3. Controlling the order of work in vLLM, one request at a time

### 3.1 What could still change at temperature zero?

Two checks narrowed the search. First, an audit of the stored 120B representations found matching values across [687 tensors](data/weights.csv), including the MXFP4 codes and scales, after accounting for the different layouts in GGUF and Safetensors. These were comparisons of stored values, not of two file hashes. The serial intervention went further: we changed neither the model file nor the running server.

Second, in the historical **immediate-answer** runs on 120B vLLM, the input vector to the output layer had [five distinct byte hashes](data/projection.csv) for each of the 464 prompts. Recomputing only the output projection in FP32 still gave five distinct A-minus-B scores on all 464. The corresponding 20B measurements were constant for every prompt. This puts a difference upstream of the last rounding step. It does not tell us its magnitude from a hash, or establish that every deliberative run diverged on its first step. This check is distinct from the [earlier work on rounded ties](https://dueyama.github.io/llm-rational-players/#rounding).

In this mixture-of-experts model, each input token is routed to four of 128 specialized networks. Several tokens may go to the same expert. The choice of expert and the order in which that expert receives its rows are two different things. Imagine assigning the same jobs to the same people twice but handing each person a differently ordered stack. The assignment can match even when the stacks do not.

We recorded the assignment IDs during **prefill**, the stage that processes the input before the model begins to generate. Our intervention sorts the rows of each expert by their original flattened assignment ID. It preserves the route, padding and unused tail. It does not rearrange words in the prompt, change the model's weights, sort the answers or impose a particular answer. During ordinary one-token-per-sequence decoding the intervention is bypassed.

### 3.2 Immediate probes: same routes, different packing

We used four additional one-token probes to inspect numerical state without a growing generated prefix. For each prompt there were eight calls per condition. First-layer routing was identical across all 16. Without the intervention we observed eight different within-expert orders. With it, eight incoming orders again reduced to one order passed to the kernel. Both the vector before the output layer and the full vocabulary score vector went from eight different hashes to one, separately for every prompt.

<a id="table-1"></a>

| Probe | Uncontrolled A − B, range | Ordered A − B, all eight | Letter in both conditions |
|:--|--:|--:|:--:|
| 5.75 | +0.250 to +2.000 | +1.000 | A |
| 0.50 | +0.250 to +0.875 | 0.000 | A |
| 0.75 | +6.750 to +8.250 | +6.625 | A |
| 4.50 | +4.000 to +4.500 | +4.250 | A |

*Table 1. Raw score differences at the one-letter answer position. These probes start in the final channel. They are not the deliberative responses below. [Per-call diagnostics](data/probes.csv).*

The result at 0.50 is instructive: the reproducible score was a tie, outside the observed uncontrolled range. The letter did not change. Fixing an order selects a repeatable computation; it need not recover a typical value, much less the most accurate one. The comparison does not identify the first floating-point operation that differed.

### 3.3 Natural completion: turn ordering on, off and on again

We selected three prompts, including the one historical change of letter and the game in Section 1. They are diagnostic examples, not a random sample. Each time we ran the three prompts serially. We alternated blocks: five passes without sorting, five with it, two without, then two with it. We compared all seven calls in each state, including those after the reversal.

<a id="table-2"></a>

| Payoff | Unordered: unique outputs | Ordered: unique outputs | Intermediate tokens, unordered → ordered | Final letter throughout |
|:--|--:|--:|--:|:--:|
| 4.50 | 7 / 7 | 1 / 7 | 307–684 → 332 | A |
| 5.00 | 7 / 7 | 1 / 7 | 392–843 → 188 | A |
| 0.75 | 7 / 7 | 1 / 7 | 160–582 → 219 | B |

*Table 2. A smaller count here means greater stability. [All 42 serial outputs, by phase](data/serial.csv).*

Variation returned when sorting was removed. Reinstating the sort reproduced the earlier ordered sequence for each prompt. At 5.00 we never saw the earlier B again, **even without sorting**. The intervention stabilized the traces in this run. It did not establish that it prevents rare changes in the final decision.

<a id="controls"></a>

## 4. Parallel inference: two controls, tested separately

vLLM can process several requests together. Even if a client sends eight calls at once, they need not reach the scheduler together or in the same order. With the same instrumented vLLM worker and asynchronous scheduler, we crossed two interventions:

- **Expert order:** during prefill, sort work assigned to each expert as in Section 3.
- **Batch and positions:** hold an entire group of requests (a wave) until all have arrived. Admit them in request-number order. Check the order actually passed to the model, rather than inferring it from the order in which responses return.

For each prompt we sent identical copies at widths 2, 4 and 8. The unit was one prompt at one width and one numbered request position: 3 × (2 + 4 + 8) = 42. Without controlled admission the number identifies the client request, not necessarily the same row at the GPU. The 4.50 prompt had eight repeats per condition, the other two had four each. An exact match required the entire 128-token sequence to agree on **every** repeat. The four conditions were rotated in balanced order.

<a id="figure-2"></a>

![Exactly repeated sequences across 42 comparisons: neither control 0, expert order only 2, batch and positions only 0, both controls 42.](figures/02-controls.png)

*Figure 2. The 128-token test. No stopping at an early answer. [Wave records and timing](data/waves.csv).*

<a id="parallel-controls"></a>

| Simultaneous requests | Neither | Expert order only | Batch and positions only | Both |
|--:|--:|--:|--:|--:|
| 2 | 0/6 | 2/6 | 0/6 | 6/6 |
| 4 | 0/12 | 0/12 | 0/12 | 12/12 |
| 8 | 0/24 | 0/24 | 0/24 | 24/24 |

Two smaller tests put these counts in perspective. When we generated only the **first** token, all four conditions scored 42/42. A test that stopped there would have missed the effect. In a separate mixed batch, alternating 4.50 and 0.75 four times across eight positions, the 128-token outputs repeated on 0/8 positions with the batch control alone and 8/8 with both controls, over four waves.

### 4.1 Could the same outputs simply be changing places?

We discarded the request numbers **for this check only**. We sorted each wave's eight output hashes, retaining duplicate copies, and counted distinct collections across repeats. If the only difference were a permutation, the count would be one.

<a id="output-sets"></a>

| Payoff | Waves | Neither | Expert order only | Batch and positions only | Both |
|:--|--:|--:|--:|--:|--:|
| 4.50 | 8 | 8 | 2 | 8 | 1 |
| 5.00 | 4 | 4 | 3 | 4 | 1 |
| 0.75 | 4 | 4 | 1 | 4 | 1 |

With expert order alone, relabeling could account for the 0.75 result. For the other two prompts even the collections changed. Controlling admission can change which requests run together, not just their numbering. This test does not separate the contributions of row order and batch composition.

<a id="restart"></a>

## 5. Would the same traces come back after a vLLM server restart?

We removed the 128-token limit, kept both controls and allowed the model to finish normally, subject to a safety cap of 3,840 generated tokens. We ran two complete rounds, stopped the server, released the GPU, loaded the same model in a new server process on the same GPU and ran two more rounds. This was one **server restart**, not a host reboot or a clean build.

Each round had nine homogeneous waves (three prompts × three widths) and one mixed wave. A request's **slot** is its initial position in the ordered batch. As requests completed, they left the batch. We did not keep empty rows alive. For each wave we recorded the remaining request order and token counts at every step.

<a id="restart-positions"></a>

| Configuration | Positions | Same intermediate sequence | Same letter | Same complete output |
|:--|--:|--:|--:|--:|
| 2 identical requests | 6 | 6/6 | 6/6 | 6/6 |
| 4 identical requests | 12 | 12/12 | 12/12 | 12/12 |
| 8 identical requests | 24 | 24/24 | 24/24 | 24/24 |
| 8 alternating requests | 8 | 8/8 | 8/8 | 8/8 |
| **All four rounds** | **50** | **50/50** | **50/50** | **50/50** |

The 200 calls all ended naturally. None was missing, invalid or capped. Intermediate lengths ranged from 177 to 1,359. Each round produced 32 A's and 18 B's. All 200 prefixes matched the corresponding 128-token test. The ten histories of how the batches shrank also repeated exactly. There were **three prompts, not 50 independent questions**. [Returned-sequence and schedule fingerprints](data/restart.csv).

### 5.1 Same position, same sequence. Different position, different sequence.

Consider the 4.50 game again. We gave the server eight exact copies of the same 134-token input, with seed 1310594. None of the requests was told its slot. Every copy returned A.

<a id="figure-3"></a>

![In slots one to eight the intermediate lengths were 426, 1359, 432, 791, 290, 279, 458 and 323 before and after restart. Each entire sequence matched its own slot.](figures/03-restart.png)

*Figure 3. Bars show intermediate token counts, not proof of identity. The identity test compared complete token IDs across all four rounds. Each panel displays one round because the second was identical.*

Slot 2 generated 1,359 intermediate tokens and slot 6 generated 279, a factor of 4.87. The two sequences first differed at token 29. These were not simply the same explanation with different endings.

<a id="figure-4"></a>

![Prefix tree: at token 28, slots 2, 6 and 8 split from slots 3 and 5. At token 29, slot 2 splits from slots 6 and 8. Those last two split at token 59.](figures/04-branches.png)

*Figure 4. Each number marks the first token at which two prefixes differed, counting from one. Splits are evenly spaced from left to right in the order they occurred. Branch lengths do not measure token counts. [All 28 pairs in each of four rounds](data/splits.csv).*

Fifteen of the 28 pairs differed at token 2. By token 59, all eight prefixes were distinct. The earliest completion was still more than 200 tokens away. Therefore, the departure of shorter requests **cannot explain the initial splits in this example**. It could still matter later. This is a tree of exact token prefixes, not a classification of reasoning strategies.

Other prompts behaved differently. At width eight, 5.00 produced four distinct 128-token prefixes and seven distinct full traces; 0.75 produced seven and eight, respectively. In all tested placements the three prompts retained their own final letter. We observed a counterexample to position invariance for traces, not for decisions.

<a id="cost"></a>

## 6. What did the two controls cost in throughput?

Timing an entire answer would mix two effects: how fast the server runs and how much text it decides to produce. The 279- versus 1,359-token example shows why that matters. For the performance comparison we gave every request the same output budget and required exactly that many tokens.

For each combination we divided total output tokens by the sum of elapsed wave times. A wave starts at the first client send and ends at the last completed response. The interval includes waiting at the admission barrier. Each entry uses 16 waves, with no outlier removal. We excluded warm-up and mixed waves. All four conditions used the same instrumentation; the baseline is **neither intervention**, not an unmodified production benchmark.

<a id="figure-5"></a>

![At widths 2, 4 and 8, throughput without versus with both controls was 284.90 versus 284.94, 462.41 versus 468.41, and 815.34 versus 774.96 tokens per second.](figures/05-throughput.png)

*Figure 5. Aggregate output tokens per second, 128 tokens per request. A throughput change is not a per-user latency change. [Per-wave times and output counts](data/waves.csv).*

<a id="fixed-length"></a>

| Tokens | Requests | Neither | Expert order | Batch only | Both | Both vs neither |
|--:|--:|--:|--:|--:|--:|--:|
| 128 | 2 | 284.90 | 283.93 | 281.33 | 284.94 | +0.01% |
| 128 | 4 | 462.41 | 467.64 | 484.89 | 468.41 | +1.30% |
| 128 | 8 | 815.34 | 803.65 | 816.93 | 774.96 | −4.95% |
| 1 | 2 | 39.92 | 36.92 | 39.90 | 38.66 | −3.17% |
| 1 | 4 | 45.96 | 44.91 | 61.73 | 59.86 | +30.26% |
| 1 | 8 | 65.57 | 63.16 | 80.58 | 77.91 | +18.82% |

At width eight and 128 tokens, the pooled reduction was 4.95%. Comparing the 16 matched waves separately gave a median reduction of 7.52% (interquartile range 0.005% to 13.95%). These answer different questions: the former measures the whole workload, the latter a typical matched wave. At widths two and four the paired interquartile ranges crossed zero. We would not treat the small increases as speedups.

One-token throughput actually increased at widths four and eight with controlled admission. Keeping a synchronized burst together can avoid splitting the input work; we did not isolate that mechanism. In a separate [serial timing test](data/latency.csv), the median paired overhead for expert ordering alone was 1.79 ms for one output token and 1.91 ms for 128 (16 pairs each). None of these tests measures the time a single user might spend waiting for seven other clients to arrive.

<a id="batch-invariance"></a>

## 7. What changed with vLLM’s built-in Batch Invariance?

For the 4.50 game, both custom controls reproduced a 1,359-token trace in slot 2 and a 279-token trace in slot 6. A researcher who sends just one copy of the question faces a different problem: **which of the eight traces should that single request reproduce?**

With [Batch Invariance](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/) enabled, the answer here was *none of the eight*. The single request generated 320 intermediate tokens. So did every concurrent copy of that question, including in the mixed waves. Their complete token sequences were identical to the single request’s.

### 7.1 A separate on/off comparison

We removed both experimental controls. With the same read-only instrumentation, we started three server processes in sequence on the same GPU: feature **ON**, feature **OFF**, then a fresh **ON** process. Only the first two supplied the speed comparison. The third repeated the natural-stop parallel test without first doing the timing and serial tests. This was a process restart, not a reboot or a cache purge. We did not repeat the OFF condition across a restart.

We set `VLLM_BATCH_INVARIANT` to `1` or `0` at launch and checked its value in the worker. The input token IDs, seeds, model revision and server arguments were unchanged. The [selected kernels](data/bi_runtime.csv) were not: across all 36 layers, attention changed from FlashInfer to Triton and expert computation from MarlinExperts to HummingIndexedExperts when enabled. The comparison therefore measures the feature as a whole. It does not identify a particular kernel as the cause of a difference.

### 7.2 Same numbered request versus same prompt

The first two processes each answered the three questions seven times serially and then ran two rounds of the same ten waves as in Section 5. This gives two different comparisons. First, match a numbered request to the same request in the other round. Second, compare every parallel response with the **first serial response to that prompt under the same setting**, regardless of request number or neighbors.

<a id="table-3"></a>

| Exact agreement within each setting | OFF | ON |
|:--|--:|--:|
| All seven serial outputs identical, by prompt | 0/3 | 3/3 |
| Same numbered request across two rounds: complete output | 0/50 | 50/50 |
| Same numbered request across two rounds: final letter | 50/50 | 50/50 |
| Parallel output identical to first serial output | 7/100 | 100/100 |

*Table 3. The denominators count prompts, matched pairs or individual parallel responses as indicated. The 50 pairs comprise 6, 12 and 24 homogeneous positions at widths 2, 4 and 8, and 8 mixed positions. [Per-response fingerprints](data/bi_natural.csv).*

Across the seven serial calls, OFF produced 7, 7 and 5 distinct complete outputs for 4.50, 5.00 and 0.75, respectively. ON produced one per prompt, with 320, 384 and 219 intermediate tokens. Only the 0.75 sequence matched the serial output obtained with our custom sort. Directly pairing OFF with ON by round and request number, **100/100 final letters** agreed but only **4/100 complete sequences** did. The decision for each prompt was A, A and B, respectively, throughout this deliberative comparison.

The fresh ON process contributed another 100 parallel responses. Across both ON processes, **200/200 matched their respective serial references**. None of the ten waves followed the same history of request order and scheduled token counts on all four rounds. Under our custom controls all ten had done so. Here the outputs repeated even though the recorded schedules varied. All 342 natural completions across the three processes stopped normally and yielded valid letters. These remain observations on three selected prompts, not a retest of all 464.

<a id="invariance-cost"></a>

### 7.3 How much throughput did Batch Invariance cost?

We applied the same timing rule as in Section 6 to a **new OFF baseline** and the first ON process. Each setting had 16 timed groups per width and output length after warm-up. The model generated exactly 128 tokens per request for the main comparison.

<a id="figure-6"></a>

![Fixed-length throughput with Batch Invariance off and on. The relative loss fell from 59% for one request to 28% for eight.](figures/06-batch-invariance.png)

*Figure 6. Total output tokens per second. The OFF and ON processes used the same instrumentation and neither custom intervention. [Fixed-length measurements](data/bi_capped.csv).*

<a id="table-4"></a>

| Requests | OFF, tokens/s | ON, tokens/s | Change | OFF, mean seconds | ON, mean seconds |
|--:|--:|--:|--:|--:|--:|
| 1 | 183.65 | 75.33 | −59.0% | 0.697 | 1.699 |
| 2 | 274.02 | 148.58 | −45.8% | 0.934 | 1.723 |
| 4 | 452.65 | 280.81 | −38.0% | 1.131 | 1.823 |
| 8 | 774.48 | 558.04 | −27.95% | 1.322 | 1.835 |

*Table 4. Change in pooled throughput relative to OFF, calculated before rounding. Times run from the first send to the last reply in a group.*

At width eight, generating the same 1,024 tokens took an extra 0.513 seconds per group on average, a **38.8% increase in elapsed time**. The 27.95% reduction in throughput and the 38.8% increase in time describe the same workload. The two percentages have different denominators.

At just one output token per request we saw no uniform penalty. At widths 1, 2, 4 and 8, throughput was 23.10, 29.92, 43.72 and 65.89 tokens/s with the option off, versus 21.31, 35.20, 43.73 and 66.74 with it on. At width two the first model step contained both requests in 6/16 OFF groups and 14/16 ON groups. This test includes input processing, scheduling and HTTP overhead. We cannot attribute the increase to faster arithmetic.

<a id="time-to-last"></a>

### 7.4 When a slower token rate still meant an earlier last answer

If the next round must wait for all eight answers, the **last** reply sets the pace. We sent eight copies of each prompt at once and let the model finish each reply naturally. With Batch Invariance on, the mean wait fell from **5.042 to 4.404 seconds** across six groups, even though the same setting slowed generation at a fixed output length.

<a id="figure-7"></a>

![At width eight, OFF to ON took 1.322 to 1.835 seconds for 128 tokens, 5.042 to 4.404 for identical prompts run to completion, and 4.396 to 4.845 for mixed prompts.](figures/07-wait-for-eight.png)

*Figure 7. Mean time until all eight requests finished, first process per setting only. There were 16 groups per setting at fixed length, six homogeneous groups at natural length and two mixed groups at natural length. [Completion records](data/bi_natural.csv).*

The middle pair of bars in Figure 7 hides a reversal. At 4.50, switching Batch Invariance on made the wait longer in both rounds. At 5.00 and 0.75, it shortened the wait in both rounds, accounting for all four comparisons in which ON finished first.

<a id="table-4b"></a>

| Payoff | OFF (s) | ON (s) | ON − OFF (s) |
|:--|--:|--:|--:|
| 4.50 | 3.736 | 4.575 | +0.839 |
| 5.00 | 7.755 | 5.446 | −2.309 |
| 0.75 | 3.637 | 3.192 | −0.445 |
| **All** | **5.042** | **4.404** | **−0.638** |

*Table 4b. Mean time from the first send to the last of eight replies, in seconds. Each prompt was tested twice per setting. The last row averages all six groups per setting. A positive difference means a longer wait with ON. Means and differences use unrounded timings from the [per-request records](data/bi_natural.csv).*

At payoff 5.00 in the second round, the eight OFF traces ranged from 169 to 985 intermediate tokens. The longest took the most time, and the group finished in 8.48 seconds. With ON, all eight traces had 384 tokens and the group finished in 5.44 seconds. Across the six homogeneous groups the mean length of the longest trace fell from 611 to 308 tokens.

These timings describe three prompts, not a general speedup. In the two groups that alternated between prompts, mean elapsed time **rose** from 4.396 to 4.845 seconds. With natural stopping, the setting can change both the token rate and the number of tokens generated.

<a id="immediate-bi"></a>

### 7.5 A repeatable decision can still miss a benchmark

In a separate immediate-answer test we ran the four probes from Section 3.2 eight times per setting, without generating intermediate text. For each prompt, the A-minus-B score varied with the option off and was constant with it on.

<a id="table-5"></a>

| Payoff | OFF: raw A − B | ON: raw A − B | OFF choices | ON choices |
|:--|--:|--:|:--|:--|
| 5.75 | −0.500 to +2.750 | +2.125 | 6 A, 2 B | 8 A |
| 0.50 | +0.250 to +0.875 | +1.250 | 8 A | 8 A |
| 0.75 | +6.625 to +8.000 | +6.250 | 8 A | 8 A |
| 4.50 | +3.875 to +4.375 | +4.000 | 8 A | 8 A |

*Table 5. A fresh comparison, distinct from Table 1. [All 64 probe calls](data/bi_probes.csv).*

At 5.75 the OFF answer switched to B on calls 5 and 8, both at −0.500. The ON answer was always A. In this [layout](data/prompts.json), B is the top row and A is the opponent’s strictly dominant column. If each player maximizes their own displayed payoff and the model anticipates that column, B yields 5.75 against A’s 3.00. The prompt did not specify that objective. The result illustrates why repeatability and agreement with a stated benchmark must be scored separately. Eight trials do not establish that enabling the option prevents rare changes of answer.

<a id="discussion"></a>

## 8. What the vLLM results mean for this experiment

### 8.1 What can we attribute to a change of engine?

The [questions that motivated this study](#jan-questions) separate two claims. On the 4.50 prompt, the 20B traces diverged at token 2, and each engine reproduced its own complete output on all five passes. The disagreement between engines was repeatable. The shared openings did not establish that token 2 determined the answer.

The same prompt provides a useful contrast at 120B. In the [earlier replay](https://dueyama.github.io/llm-rational-players/#trace-split), the two engines again began with “We have” and “We need”, but both chose A. In our [eight-copy test](#restart), 15 of 28 pairs also diverged at token 2, this time **within one vLLM batch**, and all eight chose A. An early split alone identifies neither an effect of switching engines nor a difference in the final decision.

The distinction runs both ways. If the endpoint is a strategic decision, counting non-identical strings would greatly overstate instability in this experiment. If the endpoint is reasoning length, an answer-only check would have missed a nearly fivefold difference between copies of the same input. Neither endpoint is a substitute for the other. The experiment does not tell us whether a longer trace was a better argument.

### 8.2 What did the two approaches to reproducibility in vLLM achieve?

The reversible serial test identifies within-expert ordering as a useful point of intervention on this path. The parallel test shows that controlling that order alone was insufficient to repeat all numbered outputs. With both interventions, **the mapping from initial slot to trace repeated**, even when the serving process changed. It does not follow that assigning an arbitrary new question to slot 2 will make its answer longer. The model was not given a slot label. Position here indexes an execution context; it is not a demonstrated psychological or linguistic preference.

With vLLM’s built-in Batch Invariance, the parallel requests matched their serial references even though we recorded different execution schedules. The option did not recover a uniquely correct trace. For two of the three prompts it produced a different sequence from the one that our custom sort consistently produced in serial execution.

vLLM’s [feature documentation](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/) explicitly describes the potential performance cost of making outputs reproducible. At eight requests of 128 tokens each, enabling Batch Invariance reduced throughput by 27.95% relative to its own OFF process. The 4.95% reduction for our two controls was measured against a **different baseline**, with different instrumentation and server processes. Subtracting the two percentages would not isolate the cost of position invariance. The ON/OFF comparison also changed the attention and expert kernels together. We did not identify the first arithmetic operation at which results diverged.

### 8.3 How we would design the next vLLM comparison

1. **Repeat the unchanged condition first.** Report final-letter agreement, exact trace agreement, length and invalid counts separately. Retain intermediate score diagnostics when comparing nearly tied decisions.
2. **Match the execution context.** If comparing two prompts, replay both with the same neighbors, width and slot. Then rotate the positions. A fixed slot helps replication; rotating it checks whether the effect survives reassignment.
3. **Compare like with like.** Use equal output lengths for timing, natural stops for decision quality and identical prefixes for local score comparisons. Treat repeated pairs from the same prompt as dependent.
4. **Test held-out prompts and fresh processes.** We tested restarts with both custom controls together and, separately, with Batch Invariance on. A counterbalanced series of fresh ON and OFF processes with asynchronous arrivals and unseen prompts would help separate process-to-process variation from the feature’s effects.

### 8.4 Conclusion

The vLLM documentation specifies a performance preference. Our measurements show why the outcome being measured matters. For gpt-oss-120b on vLLM 0.35.0, the final letter varied on just one of 464 prompts, while the complete output varied on all 464. The 20B model on the same installation repeated its complete output on every prompt.

In the smaller 120B experiment, fixing the batch and the order of work brought back **the same eight different traces** for one question. With vLLM’s Batch Invariance, **all eight matched the single trace obtained in isolation**. Enabling the feature reduced fixed-length throughput, but in some groups it also shortened the longest reply enough for the batch to finish sooner. For our next vLLM experiment, we would measure both tokens per second and the time to the last answer. These measurements describe this vLLM configuration and workload; they do not establish how another serving engine would respond to the same interventions.

<a id="protocol"></a>

## 9. Protocol and evidence

The custom-control runs used one NVIDIA RTX PRO 6000 Blackwell Max-Q, [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a), vLLM 0.35.0, BF16, MXFP4 MarlinExperts and FlashInfer attention. We used a single GPU, at most eight sequences, asynchronous scheduling and `FULL_DECODE_ONLY` CUDA graphs. Cross-request prefix reuse was disabled and the reported cached-token count was checked. We did not disable the KV cache used within one generation.

The built-in comparison used the same GPU, model revision, BF16 and MXFP4, graph mode, asynchronous scheduler, sequence limit and prefix-cache setting, with the backends in [Section 7.1](#batch-invariance). An observer recorded request order and scheduled token counts without sorting assignments or holding requests for admission. Concurrency denotes overlapping HTTP requests, not a guarantee of one prefill batch. For example, at width eight all 16 fixed-length 128-token groups in each setting were split at prefill.

Within each timed condition we excluded one warm-up group, then used eight groups of 4.50 and four each of 5.00 and 0.75. Natural completions were timed separately. As in the earlier procedure, serial natural calls requested candidate scores, parallel natural calls did not, and fixed-length timing requested none. We compare time within each width and protocol. Feature settings ran sequentially, not interleaved. Run order, process effects and time-varying load cannot be separated from the measured differences.

The parallel client supplied exact token IDs without additional special tokens, temperature 0, top-p 1, top-k disabled, min-p 0, repetition penalty 1, no frequency or presence penalty and a fixed seed per prompt. All deliberative inputs ended at the start of the analysis channel. The immediate probes instead started at the final response. The three deliberative fixtures were:

<a id="prompt-settings"></a>

| ID | Payoff | Top row | Explicit objective | Answer order | Input tokens | Seed |
|:--|--:|:--:|:--:|:--:|--:|--:|
| d450 | 4.50 | B | Yes | A or B | 134 | 1310594 |
| d500 | 5.00 | A | No | A or B | 126 | 912341 |
| d075 | 0.75 | A | Yes | A or B | 134 | 1310099 |

The [fixtures](data/prompts.json) include the serialized text, token IDs and prompt hashes. In the full test we compared the tokens before the six-token transition into the final channel, the single letter (token 32 or 33), the entire returned sequence including token 200002, and the termination status. For the prefix check we used the first 128 tokens of the returned sequence. No whitespace normalization or semantic matching was applied.

The [verification guide](README.md) describes the recorded fields, the intervention and the boundary of the release. The [offline checker](verify.py) reproduces the tabulations from derived records; [the figure script](figures.py) renders the plots. Raw generated reasoning and machine-specific logs are not distributed. A fingerprint permits equality checks between records; it cannot recover the language of a trace or independently establish its first split. We therefore provide the [per-pair split positions](data/splits.csv) separately.

<a id="references"></a>

## References

1. vLLM project. [Reproducibility, version 0.35.0](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) and [Batch Invariance, version 0.35.0](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/).
2. Ueyama, D. (2026). [Are Large Language Models Rational Players?](https://dueyama.github.io/llm-rational-players/) Research report. See [Section 4.6](https://dueyama.github.io/llm-rational-players/#final-margins) for the change in disagreements and [Section 4.7](https://dueyama.github.io/llm-rational-players/#trace-split) for the replay experiments.
3. Yuan, J., et al. (2025). [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](https://arxiv.org/abs/2506.09501). arXiv:2506.09501.
4. He, H. (2025). [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). Thinking Machines Lab, 10 September.
5. Pape, D., Evertz, J., and Schönherr, L. (2026). [The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility](https://arxiv.org/abs/2605.19537v4). arXiv:2605.19537v4.
6. Masoudian, S., Shafaei, P., Swain, M., and Schedl, M. (2026). [What We Observe as LLM Behavior Can Be a Side-effect of Inference Backend](https://arxiv.org/abs/2608.04714). arXiv:2608.04714.
7. Gond, R., Kamath, A. K., Ramjee, R., and Panwar, A. (2026). [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](https://arxiv.org/abs/2601.17768). arXiv:2601.17768.
8. vLLM project. [Issue #52525: Marlin MoE output depends on equivalent within-expert token ordering](https://github.com/vllm-project/vllm/issues/52525) and [proposed change #52532: Canonicalize Marlin MoE token order](https://github.com/vllm-project/vllm/pull/52532). Engineering records, not measurements of the configuration in this report.
9. Knochenhauer, J. (2026). Questions on X about [disagreement after deliberation](https://x.com/JanKnochenhauer/status/2135042401626370092), [early divergence and commitment](https://x.com/JanKnochenhauer/status/2135350618403598585) and [alignment after a shared opening](https://x.com/JanKnochenhauer/status/2135785891394154881).
