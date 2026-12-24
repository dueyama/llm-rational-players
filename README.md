# Are Large Language Models Rational Players?

**Daishin Ueyama** · Research report · 21 December 2026

[**Read the report on GitHub Pages**](https://dueyama.github.io/llm-rational-players/) · [Markdown](paper-en.md) · [Section links](LINKS.md) · [Request-level data](records/README.md) · [MIT license](LICENSE)

In a one-shot game, changing one payoff switches the predicted action. What happens if we instead change the order of the rows, exchange their labels or change how a model computes its answer?

The experiment separates the score assigned to a token, the action it denotes and whether that action maximizes the player's payoff. With 20B answering immediately under an explicit objective and “A or B,” BF16 rounding erased a lead for B on nine of 116 questions. A won those ties by its lower token ID. Replacing the vLLM answers with the recomputed FP32 output rankings would increase disagreements with Ollama from 16 to 23. Under “B or A,” it would reduce them from four to one. With “A or B” fixed and no explicit objective, immediate answers matched the benchmark on 47.3–52.7% of non-tied requests. Allowing intermediate generation raised agreement to 97.3–100% of valid non-tied responses.

[Why the effect of rounding depends on wording](https://dueyama.github.io/llm-rational-players/#tie-effects) · [Astra: four paired comparisons](https://dueyama.github.io/llm-rational-players/#table-5b)

[B-first comparison: same four conditions, reversed response wording](https://dueyama.github.io/llm-rational-players/#b-first)

![Cooperation against payoff, by local model and protocol](local/figures/04-factorial.png)

## Reproducibility in vLLM

[Read the follow-up study](https://dueyama.github.io/llm-rational-players/reproducibility/) · [Code, data and instructions](reproducibility/README.md) · [How the study started](https://dueyama.github.io/llm-rational-players/reproducibility/#jan-questions)

[vLLM’s default settings](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) favor performance over guaranteed reproducibility. We measured how often vLLM repeated the final letter and the full reasoning trace, then tested the throughput cost of Batch Invariance. To verify the tables without running inference, use `python3 -B reproducibility/verify.py` (Python 3.10+).

## Run the dialogue speed benchmark

How long do 256 pairs take on one GPU? [Results and figures](https://dueyama.github.io/llm-rational-players/benchmark/) · [Mac and NVIDIA setup, code and tests](benchmark/README.md) · [Timing data](benchmark/reference.csv). This companion experiment measures serving speed, separately from the game study below.

## Reproduce the comparisons

Use Node.js 22 or later, from this directory. The checks use built-in modules only. No API key, GPU or model download is required.

```sh
node scripts/check-records.mjs
node local/verify.mjs
node local/rounding.mjs
node local/trace-check.mjs
node api/verify.mjs
node align.mjs
node api/paired.mjs
node api/order-check.mjs
```

The API verification step rewrites three derived files: `api/summary.csv`, `api/by-payoff.csv` and `api/costs.csv`. It does not alter the request-level data. [Data documentation](records/README.md) explains the scores, missing values and joins. The data include 18,560 local requests, 3,296 hosted responses and separate numerical probes. The 4,640 paired projections describe existing requests, not additional choices.

## Inspect the experiment

[Check the 20B weights across GGUF and Safetensors](instrumentation/weights.md) · [Python code](instrumentation/game_weights.py) · [Recorded results](instrumentation/weights/complete.json). This optional CPU check requires the two model distributions. The report's [local protocol](https://dueyama.github.io/llm-rational-players/#local-protocol) describes its scope.

[Measurement code](instrumentation/README.md) includes the 20B output-layer hook and the FP32 buffer probe. The [request inspector](scripts/request.mjs) prints the input for any numbered data row without transmitting it. Row numbers start at 1 after the CSV header.

```sh
node scripts/request.mjs immediate 1
node scripts/request.mjs instant-ba 1
node scripts/request.mjs instant-no-goal 1
node scripts/request.mjs deliberative 1
node scripts/request.mjs api 1
```

## Static site

The self-contained project directory includes [index.html](index.html) and its local image assets. It can be served directly from the repository root. The [link index](LINKS.md) lists stable fragments for sharing individual results. To regenerate both HTML reports from [the game study](paper-en.md) and [the reproducibility study](reproducibility/paper-en.md), use Node.js 22+ with `marked@17.0.5` installed and run `node scripts/build.mjs`. No build tool is needed for reading.

## License and attribution

The original code, report, figures and data extracts are provided under the [MIT License](LICENSE), to the extent the author holds rights in them. Quoted source lines retain their original terms: [vLLM](https://github.com/vllm-project/vllm/blob/v0.35.0/LICENSE) and [Triton](https://github.com/triton-lang/triton/blob/v3.8.0/LICENSE). See references 13–14 for the exact files and lines. Model weights and third-party software are not distributed here.
