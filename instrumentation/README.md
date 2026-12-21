# Measurement code

The two source files are the small probes used to inspect the output layer. They are not needed for offline verification.

- [game_head_pair.py](game_head_pair.py) is the gpt-oss-20b observer for vLLM 0.35.0. A forward hook records one output position and recomputes the projection with the same BF16 inputs and weights and FP32 output. The shape assertion is specific to 20B. The observer writes only when a file named `armed` exists in the experiment's `GAME_PAIR_DIR`. Its diagnostic argmax is not used to select an answer. Compare it with the emitted tokens in [immediate.csv](../records/immediate.csv).
- [game_logits250.c](game_logits250.c) records the two FP32 buffer entries from a dedicated llama-server process for the single-prompt diagnostic. Its output consists of a position, two hexadecimal floats and two library paths. The exported [probe records](../records/probe-250.jsonl) omit the paths. The probe is specific to the tested Linux build and is not a general client for Ollama.

The private host scheduler, environment setup, model files and service-management code are intentionally outside the research package. The supplied [request inspector](../scripts/request.mjs) reconstructs inputs without starting a server. Local model aliases may depend on deployment. The API bodies are reconstructions from the study design, not authenticated HTTP transcripts.
