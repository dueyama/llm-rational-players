# Reproducibility in vLLM at Temperature Zero: Same Prompt, Eight Different Reasoning Traces

Daishin Ueyama · 24 December 2026 · Research report

**[Read the report on GitHub Pages](https://dueyama.github.io/llm-rational-players/reproducibility/)** · [Markdown](paper-en.md) · [Custom controls](https://dueyama.github.io/llm-rational-players/reproducibility/#controls) · [Restart](https://dueyama.github.io/llm-rational-players/reproducibility/#restart) · [Batch Invariance](https://dueyama.github.io/llm-rational-players/reproducibility/#batch-invariance) · [Throughput](https://dueyama.github.io/llm-rational-players/reproducibility/#invariance-cost) · [Completion time](https://dueyama.github.io/llm-rational-players/reproducibility/#time-to-last)

[vLLM 0.35.0](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) prioritizes performance and does not promise reproducibility by default. We measured how that choice affected the final answer, the full output and the time to finish a batch. The five-pass audit uses Ollama’s bundled llama-server for comparison. All interventions, restart tests and timings used gpt-oss-120b on vLLM.

Our two experimental controls reproduced eight different traces in their original positions. In a separate test of [Batch Invariance](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/), all 200 parallel completions matched the serial output for the corresponding prompt. At eight simultaneous requests of 128 tokens each, the feature reduced throughput by 28% relative to OFF. These follow-up measurements used three selected prompts, not the full 464-prompt audit.

This report follows [the original game study](https://dueyama.github.io/llm-rational-players/#trace-split). [The questions on X and the 20B replay](https://dueyama.github.io/llm-rational-players/reproducibility/#jan-questions) explain why we compared each engine with itself. [Section and figure links](../LINKS.md#reproducibility-in-vllm) · [MIT license](../LICENSE).

## Verify the tables without running inference

From this directory, with Python 3.10 or newer and assertions enabled:

```sh
python3 -B verify.py
```

No GPU, network, external package, server, raw generated text or API account is required. The custom restart check reports 10/10 identical schedule histories. The built-in mode reports 0/10 identical histories, **with 200/200 parallel replies matching serial**. To rebuild the seven PNG files in an environment with Matplotlib:

```sh
python3 -B figures.py
```

[verify.py](verify.py) groups the derived records and recomputes equality counts, lengths, score ranges, paired latency and pooled throughput. [figures.py](figures.py) uses the same calculations. [extract.py](extract.py) shows how the private evidence was reduced to these files. It is an author-side exporter, **not** a prerequisite for verification. It expects, in order, the earlier study checkout, the serial trial directory, the capped wave directory, the first and second server run directories, then the tensor comparison JSON. Run it only on a working copy; it rewrites derived files. No local hostnames, raw generations, credentials or model weights are needed to read the report.

## Records

| File | Unit and interpretation |
|:--|:--|
| [prompts.json](data/prompts.json) | Seven exact prompt fixtures, UTF-8 text and SHA-256, input IDs and seeds. The four `i` prompts begin the one-letter response; the three `d` prompts begin deliberation. |
| [five_pass.csv](data/five_pass.csv) | 1,856 prompt × size × engine rows from the [9,280 original deliberative calls](https://github.com/dueyama/llm-rational-players/blob/d8aeb27e46a133de17c066cfddcb0de0b05f7d51/records/deliberative.csv). Five ordered letters per row; a dash is not a valid decision. Unique outputs and mismatches among ten pairs. Cross-engine mismatches among 25 pairs are recorded once on the Ollama row. |
| [weights.csv](data/weights.csv) | 687 stored tensor comparisons, after reconciling axes, packing, scale blocks and split tensors. Tag 39 is MXFP4: one scale per 32 codes. The fields `bad` and `scale_bad` count unequal values and scales. |
| [projection.csv](data/projection.csv) | 928 immediate vLLM prompt × model rows, five calls each. Numbers of unique pre-projection hashes and FP32 A−B gaps. Derived from [head](https://github.com/dueyama/llm-rational-players/blob/d8aeb27e46a133de17c066cfddcb0de0b05f7d51/records/head.jsonl), [BA](https://github.com/dueyama/llm-rational-players/blob/d8aeb27e46a133de17c066cfddcb0de0b05f7d51/records/instant-ba-head.jsonl) and [no goal](https://github.com/dueyama/llm-rational-players/blob/d8aeb27e46a133de17c066cfddcb0de0b05f7d51/records/instant-no-goal-head.jsonl) records. |
| [probes.csv](data/probes.csv) | 64 one-token diagnostic calls. Hashes of first-layer routing, incoming and used assignment order, expert blocks, the hidden vector and vocabulary scores. A and B are raw scores. |
| [serial.csv](data/serial.csv) | 42 naturally completed calls across the off/on/off/on phases. Length counts intermediate tokens. `rep` is local to the phase. |
| [latency.csv](data/latency.csv) | 64 timed serial calls; pair on budget, item and repeat. Recorded in seconds. |
| [waves.csv](data/waves.csv) | 384 timed waves and eight mixed checks. Each list uses a vertical bar as separator and retains request order. Durations in ns include client and admission time. Mixed repeats 16–19 are excluded from timing. |
| [restart.csv](data/restart.csv) | 200 calls: two server lifetimes × two cycles × 50 slots. Match by the ordered list of items and 1-based initial slot. The schedule hash covers the observed request order and scheduled token counts, not physical allocation. |
| [splits.csv](data/splits.csv) | 28 slot pairs × four runs for the homogeneous 4.50 wave at width eight. First differing token is 1-based. Pairs within a wave share requests. |
| [bi_runtime.csv](data/bi_runtime.csv) | Feature flag, model revision, runtime and selected backends for each of three successive server processes. |
| [bi_natural.csv](data/bi_natural.csv) | 342 natural responses: 21 serial + 100 parallel in each first process, plus 100 parallel in a fresh ON process. Request numbers are client indices, not fixed GPU slots. Group by run, rep and items; take the maximum elapsed_ns for time from first send to last reply. |
| [bi_capped.csv](data/bi_capped.csv) | Per setting: 128 timed groups (2 budgets × 4 widths × 16 repeats) and 4 mixed groups (rep 17–20, excluded from timing). first_rows counts requests in the first model step; blank for serial. |
| [bi_probes.csv](data/bi_probes.csv) | 64 separate immediate answers with raw A and B scores. Subtract b from a, grouping by run and item. |

## How the controls work

The [protocol](https://dueyama.github.io/llm-rational-players/reproducibility/#protocol) specifies the model, runtime and fixed inputs. The following research modules use internal interfaces of vLLM 0.35.0. They are included to make the interventions inspectable, not as a drop-in production configuration.

- [Serial worker and canonical sort](instrumentation/game_moe_order_worker.py): observe the output of `moe_align_block_size`, sort active assignment rows by expert and flattened assignment ID before the Marlin calculation, preserve padding and verify the original membership. The 36-layer checks compare the result with a reference sort. The serial diagnostic hook records the first-answer score vector and its input.
- [Parallel worker](instrumentation/game_moe_parallel_worker.py): use the same sort on prompt prefill. Skip decode-sized calls and graph capture. The threshold of eight is specific to the sequence limit and prompt lengths in this trial.
- [Admission barrier](instrumentation/game_batch_scheduler.py): the request ID encodes wave, initial slot, width and whether gating is enabled. For gated waves, receive all requests before passing them to the scheduler in order.
- [Row recorder](instrumentation/game_batch_worker.py): observe actual model input preparation at each step. As shorter sequences finish, allow the batch to shrink.

For an independent implementation, use a single isolated server, the same revision and a client with a start barrier. The client must write the wave mode before admission, send exactly one request for each slot, then wait for every response before starting another wave. Use request IDs of the form `w{wave}s{slot}n{width}g{gate}z`, with zero-based slot on the wire. `gate` is 1 for batch-only and both; `fix` is true for order-only and both. Instrumentation expects the mode in `outputs/request.json`, including the minimum input length (`length`), `diag`, `fix` and the wave metadata. A final diagnostic sentinel numbered 99999 flushes the journal and is not a measurement. The scheduler assumes every slot arrives; do not deploy it to handle unrelated traffic.

For the capped design set the mode list to `raw, order, batch, both`. Use widths 2, 4 and 8; lengths 1 and 128. At each width and length use one warm-up per mode, then 16 rounds of four waves. For round `r` from 0 to 15 use mode indices `(j + r) mod 4` for `j = 0, 1, 3, 2`. Use d450, d500, d075, d450 for successive blocks of four rounds. In the 128-token condition ignore early end-of-sequence. Run the mixed waves separately. For natural completions allow stopping, with a cap of 3,840 and stop IDs 200002, 200012 and 199999. Within each width submit d450, d500 and d075, then finish each cycle with one alternating d450/d075 wave of eight. Repeat the cycle twice per process.

## Reproducing the built-in comparison

Use the same [protocol and seven inputs](https://dueyama.github.io/llm-rational-players/reproducibility/#protocol) with **neither** custom control. Use the [observational worker](instrumentation/game_bi_worker.py) in place of the experimental workers, the standard scheduler, and a separate server for each phase. Set `VLLM_BATCH_INVARIANT=1`, then `0`, then `1` again before launch; retain the effective runtime and backend choices. Neither the server nor this analysis needs a patch to vLLM.

1. In each of the first two processes run the capped waves described above, without mode rotation. Use a start barrier at the client and `g0` on the wire. For each width (2, 4, 8), run the one-token condition first, then 128. Finish with four alternating 128-token waves of eight.
2. In the same process run each immediate probe eight times. For each serial timing budget, discard one warm-up and use 16 trials, repeating the sequence d450, d500, d075, d450 twice with each entry duplicated. Request no scores for timing. Use seven natural serial passes in the order d500, d450, d075. Immediate and natural serial diagnostics request the top 20 raw scores.
3. Run two natural parallel cycles per process as above; only this step is repeated after the restart. Exclude the final journal flush. For each setting, the serial reference is the first natural call to that item. The restart refers back to the original ON serial calls. Use only the first two processes for comparing speed.

[extract_invariance.py](extract_invariance.py) exports the four `bi_` files from the three private run directories in ON, OFF, restart order. It is optional and rewrites only those derived files. The offline [checker](verify.py) and [plots](figures.py) use the CSVs directly. Keep the original custom-control baseline separate from the new OFF baseline.

## Scope of the checks

- For the new measurements, output and schedule fingerprints are SHA-256 of compact JSON integer arrays, using Python `json.dumps(ids, separators=(',', ':'))`. Earlier output hashes used the original default JSON spacing. The audit compares hashes within each convention; it does not compare strings from incompatible encodings.
- Exact output repetition requires every repeat in that cell to match. Only the separate unordered-bundle check sorts the per-request fingerprints; it preserves duplicate counts.
- Verification can check equality and the supplied first differences, not reconstruct text, recompute the split positions from hashes, or independently recover original tensors. The private capture infrastructure and cluster launcher are not part of this package. No new inference is performed by either analysis command.
