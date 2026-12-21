# Did the two gpt-oss-20b distributions store the same weights?

Yes, for the two artifacts in [§3.2](https://dueyama.github.io/llm-rational-players/#local-protocol). The original check found **zero mismatches** across 20,914,757,184 values (including biases and related entries) and 597,196,800 MXFP4 scales. We used the distributed files as they were, not a fresh conversion from one to the other.

[Python checker](game_weights.py) · [Summary](weights/complete.json) · [459 tensor records](weights/tensors.json)

## 1. Identify the inputs

Use a 64-bit machine with Python 3.12 and NumPy 2.3.5. The checker memory-maps both sets read-only and reads them for hashing and comparison. Allow about 28 GB of disk space for the inputs. No GPU, running server, API key or network access is needed once the files and Python dependency are in place. This repository does not distribute the models.

- **OpenAI Safetensors:** from [openai/gpt-oss-20b at revision 6cee5e81](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee), place the following four files together. Use the actual weights, not Git LFS pointers.

```text
model-00000-of-00002.safetensors
model-00001-of-00002.safetensors
model-00002-of-00002.safetensors
model.safetensors.index.json
```

- **Ollama GGUF:** locate the model layer of [gpt-oss:20b](https://ollama.com/library/gpt-oss:20b). In the model store, inspect `manifests/registry.ollama.ai/library/gpt-oss/20b`. Find the layer with media type `application/vnd.ollama.image.model`. Pass its binary file under `blobs/`, not the manifest, config or template. The model tag may change. The exact layer used here is:

```text
sha256-e7b273f9636059a689e3ddcab3716e4f65abe0143ac978e46673ad0e52d09efb
```

The checker pins the SHA-256 of **each** file in [its source](game_weights.py). These are five independent identity checks, not a comparison of a GGUF hash with a Safetensors hash. A digest mismatch means the input is not the tested artifact. Do not substitute a different quantization or change the pins to force a pass.

## 2. Run from the repository root

Use a fresh output directory. The following example assumes a POSIX shell. Replace the two example input directories with your own.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5
.venv/bin/python instrumentation/game_weights.py \
  --hf-dir /path/to/openai-gpt-oss-20b \
  --gguf /path/to/ollama/models/blobs/sha256-e7b273f9636059a689e3ddcab3716e4f65abe0143ac978e46673ad0e52d09efb \
  --out _private/weights-20b
```

The script never starts inference or writes to model files. Exit status 0 means exact agreement, 1 means a completed comparison with differences, and 2 indicates a usage or input error (for example, a missing file, a wrong hash or an existing output directory). A failed input check is **not** evidence of a tensor mismatch.

## 3. Verify the results

In `complete.json`, expect `hf_count` and `gg_count` of 459, `values` of 20914757184, `scales` of 597196800, zero for `bad`, `scale_bad` and `mismatched_tensors`, and `equal: true`. The GGUF type counts are 289 F32, 98 BF16 and 72 MXFP4 tensors. To compare every record to the archived run:

```sh
cmp instrumentation/weights/tensors.json _private/weights-20b/tensors.json
```

With the supplied checker and LF line endings, no output and exit status 0 mean the files are identical. The [reference summary](weights/complete.json) omits the original job identifier, labels the GGUF hash as `gguf` and includes the index digest from the experiment's file manifest. The per-tensor records contain no weights.

## What exactly is compared?

1. Match tensor names and shapes across the two layouts. For the merged expert gate/up projections, compare even and odd rows separately (`part` 0 and 1). A null part means the full tensor is used.
2. For each MXFP4 block, check the scale byte and reorder the packed nibbles to compare all 32 four-bit codes. No dequantization or tolerance is involved.
3. Compare BF16 and F32 bit patterns. When a BF16 field is stored as F32 on the GGUF side, append 16 zero bits to the BF16 representation before comparing.
4. Check the index, total size and coverage of the Safetensors entries. Each output row identifies the GGUF name, corresponding Safetensors entry, slice, type tag, number of values and separate mismatch counts for values and scales.

The public version replaces the experiment's scheduler and machine-specific paths with CLI arguments. It checks digests before parsing and also pins the index. The tensor comparison follows the original measurement; see also [Ollama's format conversion at v0.32.6](https://github.com/ollama/ollama/blob/v0.32.6/convert/convert_gptoss.go).

This establishes equality of stored values for these **20B** files. It does not establish the conversion history, equality of runtime arithmetic, identical tokenization or identical answers. For **120B**, we checked file identities only; we did not repeat this cross-format comparison.
