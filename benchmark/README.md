# How far can you push a single model?

[Results and figures](https://dueyama.github.io/llm-rational-players/benchmark/) · [76 timed blocks (CSV)](reference.csv) · [Original prompts](workload.py) · [Client](run.py)

Run a short dialogue workload against **one** local gpt-oss-20b server. One pair means two sequential requests: a public sentence, then a JSON reflection on a **fixed** transcript. The second prompt does not depend on the first reply. Parallelism is across pairs, not model copies. This measures delivery of usable answers, not game performance.

## 1. Start small

Clone the repository. The Python client uses only the standard library (Python 3.10+). The tests do not need a model.

```sh
git clone https://github.com/dueyama/llm-rational-players.git
cd llm-rational-players/benchmark
python3 -B test_run.py
```

If you already have the model in [Ollama](https://docs.ollama.com/faq) with the local service running:

```sh
ollama list
python3 run.py --engine ollama --out runs/ollama-one
```

If missing, `ollama pull gpt-oss:20b` downloads a large model. This is a smoke test. The timed Ollama profile below used a dedicated server. For the main experiment follow sections 2–3 instead. Do not load the model twice on the same machine.

**Resource precautions.** Use a machine you control or have permission to use. Check existing work, memory pressure, swap and available disk space before loading the model. The example server commands are hardware-specific, not universal safe limits. Start at width 1. Increase in steps only while there is ample headroom. Monitor Activity Monitor → Memory on macOS or `nvidia-smi` and `free -h` on Linux. Stop on rising pressure, swap growth, competing workloads or CPU fallback. The client has no system watchdog. Interrupting it may leave submitted work on the server. Stop only your own server (Ctrl-C in its terminal); verify memory is released. Do not expose these endpoints to the network.

## 2. Prepare one vLLM server

Use two terminals in this directory, the first for the server and the second for the client. Do not run both installations on the same environment. These are the reference versions, not a guarantee that historical wheels are available for every OS. A compatible existing installation is fine; report changes. No API key is needed for local inference.

**Linux / NVIDIA.** The original used Python 3.12, a 96 GB RTX PRO 6000 Blackwell Max-Q, one GPU, and vLLM 0.35.0. See [vLLM installation](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'vllm==0.35.0'
```

**Apple silicon.** The M4 mini used native arm64 Python 3.13, 32 GB, [vLLM Metal](https://github.com/vllm-project/vllm-metal) 0.35.0 and MLX 0.32.5. These are the wheels used for that run. The core wheel's CPU label does not mean the plugin runs inference on CPU. The plugin can require a specific Torch build; the original setup installed its bundled Torch requirements when present.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install \
  'https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl#sha256=31e7b8ca7809374be4040c48911f433a8e8a1a27909e7f96231585a0388653c7' \
  'https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0/vllm_metal-0.35.0-cp313-cp313-macosx_15_0_arm64.whl#sha256=3fb6cedfd1f647338b2352a6c0325c2de8851bea9c170e7763d121311674b754' \
  'mlx==0.32.5'
pins=.venv/lib/python3.13/site-packages/vllm_metal/requirements-torch.txt
if test -f "$pins"; then python -m pip install -r "$pins"; fi
```

**Model, either platform.** Use the pinned [OpenAI snapshot](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) (native MXFP4). The following fetches the ten top-level files in [weights.json](weights.json) and verifies their SHA-256 digests. Allow space for weights, packages and caches. No weights are redistributed here.

```sh
python fetch_model.py
```

**Start one server**, not both. For a first smoke test use 1 instead of 64 for `--max-num-seqs`. Restart your own server at the desired limit only after checking capacity. On a smaller GPU the model may not fit the 40% target. This is a memory planning setting, not an enforced quota.

Linux / NVIDIA:
```sh
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port 8000 --model ./model --served-model-name gpt-oss-20b \
  --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 64 \
  --gpu-memory-utilization 0.40 --generation-config vllm --seed 0
```

Apple silicon:
```sh
VLLM_MLX_DEVICE=gpu VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port 8000 --model ./model --served-model-name gpt-oss-20b \
  --tensor-parallel-size 1 --max-model-len 4096 --max-num-seqs 64 \
  --kv-cache-memory-bytes 536870912 --max-num-batched-tokens 1024 \
  --generation-config vllm --seed 0
```

Wait for startup. Confirm the GPU path in server logs (CUDA, or MLX device GPU and native Metal kernels). Record the actual backend, KV budget and software versions. Leave the server running for **one** profile. Start with a fresh server before a reference run to avoid extra cache history.

## 3. Run the client

In the second terminal, from `benchmark/`, try one pair, then eight. Each command needs a **new** output directory. For custom ports use `--port`. Defaults: vLLM 8000 and Ollama 11434 on 127.0.0.1 only.

```sh
python3 run.py --out runs/one
python3 run.py --width 8 --out runs/eight
```

Pick the matching profile **only after testing available headroom**. The client refuses more than eight without `--allow-wide`. For an intermediate step use e.g. `--width 16 --allow-wide`. The profiles do not have the same total workload.

|Experiment|Command|Schedule|
|---|---|---|
|RTX, fixed 256-slot server| `python3 run.py --profile fixed256 --allow-wide --out runs/fixed256` |Start a fresh server with `--max-num-seqs 256` only after confirming capacity. One burst per width from 1 to 256, doubling each time. Exactly N jobs with IDs 1–N. No restarts or refills.|
|Both Macs and the RTX control, 64 slots| `python3 run.py --profile fixed64 --allow-wide --out runs/fixed64` |Fresh server, `--max-num-seqs 64`. Same first seven bursts as above (1 to 64). On both Macs use the 512 MiB cache and 1,024-token batching limit throughout.|
|RTX, original sweep| `python3 run.py --profile sweep64 --allow-wide --out runs/sweep` |64 pairs at each width 8,16,32,64 with IDs 1–64, then 64,32,16,8 with IDs 65–128. Free clients take the next pair.|
|Earlier matched bursts on both Macs and RTX vLLM| `python3 run.py --profile metal64 --allow-wide --out runs/metal` |Use this same command on each machine. Submit 8, 16, 32, then 64 pairs in separate bursts, IDs 1–N each time. No refills. The profile name selects the schedule, not the device.|
|Standalone 64| `python3 run.py --width 64 --allow-wide --out runs/b64` |One burst, IDs 1–64. Same inputs, different prior cache history.|
|RTX, 128 follow-up| `python3 run.py --width 128 --allow-wide --out runs/b128` |One burst, IDs 1–128. **First restart your server with --max-num-seqs 128**. Tested only on the 96 GB RTX, not on a 32 GB Mac.|
|MacBook Pro, initial Metal test| `python3 run.py --profile book16 --allow-wide --out runs/book-metal` |One warm-up and one burst each at 1, 2, 4, 8 and 16, restarting IDs at 1. Only the first point was measured at 512 MiB; see below.|
|MacBook Pro, 192 MiB, 8 slots| `python3 run.py --profile book8-kv192 --allow-wide --out runs/book-eight` |One burst each at 1, 2, 4 and 8. Separate server.|
|MacBook Pro, 192 MiB, 16 slots| `python3 run.py --profile book16-kv192 --allow-wide --out runs/book-sixteen` |One burst each at 1, 2, 4, 8 and 16. This is the MacBook engine comparison only.|
|RTX, 256 follow-up| `python3 run.py --profile wide256 --allow-wide --out runs/wide` |Fresh vLLM server with `--max-num-seqs 256`. Run IDs 1–128, then 129–256, then 1–256 together, in this order. No restart between blocks.|
|RTX, Ollama bursts| `python3 run.py --engine ollama --port 11523 --threads 8 --profile metal64 --allow-wide --out runs/ollama-bursts` |Same schedule as the earlier mini run starting at 8. The name metal64 selects the schedule, not a device.|

For the [cross-device plot](https://dueyama.github.io/llm-rational-players/benchmark/#rtx-macs), select `fixed256` for RTX and `fixed64` for M1 Max and M4 (turn 0, vLLM or vLLM Metal). Each server starts once, warms up once and runs 1, 2, 4, 8, 16, 32 and 64 jobs in order. Only the RTX continues to 128 and 256. To match the server limit as well, use `fixed64` on all three. The earlier `metal64` runs start at 8; do not splice the two schedules. Run `python3 test_run.py` to check the reference series for missing or duplicate points.

**2021 MacBook Pro, M1 Max (32-core GPU, 32 GB).** For the five `M1 Max, ollama, burst` rows use Ollama 0.32.6 and the same model as the RTX. At each step start a fresh private server with a slot count equal to the client width. Here is the one-pair example, in separate terminals:

```sh
OLLAMA_HOST=127.0.0.1:11523 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 \
  OLLAMA_MAX_LOADED_MODELS=1 GOMAXPROCS=5 OLLAMA_NO_CLOUD=1 ollama serve
```

```sh
python3 run.py --engine ollama --port 11523 --threads 5 --width 1 --out runs/book-1
```

Stop **only your dedicated server** after each burst. Verify memory recovery, full Metal offload and the observed slot count. Only with headroom, repeat with 2, 4, 8 and 16 in both the slot setting and client width, using a new output directory each time and adding `--allow-wide` at 16. Each burst uses IDs 1 through its width after warm-up. Our separate safety monitor recorded normal pressure and no swap, but its post-run compressed-memory check stopped escalation after all 16 pairs were saved. The portable client does not implement these safety checks.

**MacBook Pro, Metal.** Use the mini's weights and package versions. In the Apple silicon server command above use `--max-num-seqs 16` and **only for that command**, prefix the invocation with `PYTHONPATH="$PWD/preload5"` from this directory. The [experimental load hook](preload5/sitecustomize.py) applies the MLX-LM GPT-OSS weight conversion one tensor at a time to limit transient memory during loading. It is specific to this model and software stack, not a general installation step. Check for `Converted 531` and the GPU log lines. We used five CPU threads for OMP, OpenBLAS and Accelerate. Each profile keeps the Metal server up between widths, unlike our Ollama runs. In the initial 512 MiB run we stopped after one valid pair: system-wide compressed memory rose by 1.01 GiB, above the 0.75 GiB reserve threshold for advancing. To reproduce only the measured point, run `python3 run.py --width 1 --out runs/book-metal-one` (0.1 s metric sampling rather than the profile’s 0.5 s). Do not use the full profile without independently monitoring memory and power.

For each follow-up, **start a fresh server** with the same load hook, replacing the cache argument with `--kv-cache-memory-bytes 201326592` and setting `--max-num-seqs` to 8 or 16 as appropriate. The client profile sets only the request schedule, not the server configuration. Each run starts with one untimed pair (ID 0) and restarts the timed IDs at 1 for every burst. Stop if memory pressure rises. Our separate monitor required normal pressure, no new swap-outs after server readiness, and less than 1.5 GiB of additional compressed memory since launch. Before increasing width we also required less than 0.75 GiB of additional compression since server readiness. The successful runs used a different cache budget and monitoring baseline from the initial attempt; they do not establish a minimum memory requirement.

**MacBook Pro, 64-slot follow-up.** With the same load hook and thread settings, use the mini’s 64-slot, 512 MiB command and `fixed64` for the full 1–64 comparison. The earlier runs below used `metal64` (8–64). Do not escalate without memory, thermal and power checks. Our separate safety monitor required the preceding burst to have <37% sampled KV usage before doubling, no preemptions, and the same memory limits as above. The first attempt (`book64-first` in the CSV, same schedule stopped after 32) halted because one reply wrapped JSON in Markdown. On a fresh server we allowed a single such reply to proceed to the next width if the enclosed JSON passed, without changing scoring or resource limits. Both attempts counted that pair as invalid. The portable client reports exit 2 for incomplete validity after writing the summary.

**RTX Ollama setup.** Only on an idle machine with ample capacity, use a dedicated loopback instance with an unused port, the previously tested model and no other server holding the GPU. The 96 GB card ran Ollama 0.32.6, gpt-oss:20b (MXFP4, manifest SHA-256 `17052f91a42e97930aa6e28a6c6c06a983e6a58dbb00434885a0cf5313e376f7`). The final run used these settings; begin with one slot for capacity checks, not 64.

```sh
env -u DISPLAY OLLAMA_HOST=127.0.0.1:11523 OLLAMA_NUM_PARALLEL=64 \
  OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_MAX_LOADED_MODELS=1 GOMAXPROCS=8 \
  OLLAMA_NO_CLOUD=1 ollama serve
```

Check for 25/25 GPU layers and 64 slots of 4,096 tokens each in the server log. The reference `peak_slots` counts simultaneous active (slot ID, task ID) pairs between `launch_slot_` and `release`, excluding warm-up, with two starts and two releases per pair. The portable client does not read the server log. Leave this field blank if unavailable. We did not try 128 or 256 Ollama slots.

For Ollama, `--engine ollama` uses raw generation with thinking disabled, context 4,096, a 30-minute keep-alive and backend sampling defaults except seed and temperature. Client width is **not** server concurrency. If controlling your own Ollama instance, set `OLLAMA_NUM_PARALLEL` before launch and verify slots and GPU use independently. More slots can reserve substantial memory. Do not use Ollama as a substitute for a vLLM reference row.

## 4. Read and share the result

* Each run excludes one warm-up pair (ID 0) and all server startup time. Raw Harmony prompts use a final-channel prefix and a trial ID. Each request uses seed 930100150 + ID, temperature 0.2, stop `<|end|>`, and a 256/512 output cap. vLLM adds top-p 0.9, top-k 40, repetition penalty 1.1 and no automatic special tokens. Outputs and timings are not deterministic.
* `summary.json` has one row per block. `elapsed_s` is time to finish the whole block. Median and inclusive P95 are measured from worker start, excluding client queue time. Pair timings include invalid pairs. A pair counts toward pairs/min only if both requests stop normally, the sentence is nonempty and the reflection parses as JSON with all six required keys. This checks format, not meaning. Output tokens/s includes all replies. Nonzero exit: inspect partial files. Exit 2 can indicate an invalid pair or a CLI usage error.
* `pass*.json` contains outputs, prompt hashes, timings and sampled metrics. To combine two passes concatenate pair durations before calculating the median and P95; divide total valid pairs by summed seconds and multiply by 60. Do not average rates. The reference CSV gives individual blocks, not pooled quantiles. Filter by engine and profile first: the standalone 128 and the two 128 blocks in wide256 have different server limits and cache histories. The 256 burst replays the complete inputs of the preceding two blocks, which can favor prefix reuse.
* `peak_running` is sampled from the local vLLM server every ~0.1 s (~0.5 s for metal64, all book profiles and fixed64/fixed256 at widths ≥8). Use a dedicated single-model instance. A lower sample may mean a missed peak or queuing; null means unavailable, **not zero**. KV fraction is of the server's cache pool, not device RAM. No concurrency inference is made from Ollama client counts.
* For comparisons, share the summary, command, chip, memory, OS, engine/plugin versions, model revision, server limits, GPU verification and any memory warnings. Review files before sharing. Do not include hostnames, private paths or credentials. The scripts never publish results.

[Back to the report](../README.md) · [MIT license](../LICENSE)
