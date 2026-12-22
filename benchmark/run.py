#!/usr/bin/env python3
"""Local paired-generation benchmark. Does not launch a server or fetch weights."""
import argparse
import concurrent.futures as cf
import json
import statistics as st
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

from workload import CASES, prompt_hash, trial_prompt, valid_output


BURSTS = {
    "fixed64": (1, 2, 4, 8, 16, 32, 64),
    "fixed256": (1, 2, 4, 8, 16, 32, 64, 128, 256),
    "metal64": (8, 16, 32, 64),
    "book16": (1, 2, 4, 8, 16),
    "book8-kv192": (1, 2, 4, 8),
    "book16-kv192": (1, 2, 4, 8, 16),
}


def sampling_interval(profile, width):
    if profile in ("fixed64", "fixed256") and width < 8:
        return 0.1
    return 0.5 if profile in BURSTS else 0.1


def plan(profile, width):
    if profile == "sweep64":
        for turn, widths in enumerate(((8, 16, 32, 64), (64, 32, 16, 8))):
            for w in widths:
                yield turn, w, range(1 + 64 * turn, 65 + 64 * turn)
    elif profile == "wide256":
        yield 0, 128, range(1, 129)
        yield 1, 128, range(129, 257)
        yield 0, 256, range(1, 257)
    elif profile in BURSTS:
        for w in BURSTS[profile]:
            yield 0, w, range(1, w + 1)
    else:
        yield 0, width, range(1, width + 1)


def payload(engine, model, case, number, threads=None):
    common = dict(model=model, prompt=trial_prompt(case, number), stream=False)
    settings = dict(temperature=0.2, seed=930100150 + number, stop=["<|end|>"])
    limit = CASES[case]["num_predict"]
    if engine == "ollama":
        if threads is not None:
            settings["num_thread"] = threads
        return dict(**common, raw=True, think=False, keep_alive="30m",
                    options=dict(**settings, num_ctx=4096, num_predict=limit))
    return dict(**common, **settings, top_p=0.9, top_k=40, repetition_penalty=1.1,
                max_tokens=limit, add_special_tokens=False)


class Client:
    def __init__(self, engine, model, port, timeout, threads=None):
        self.threads = threads
        self.engine, self.model, self.port, self.timeout = engine, model, port, timeout

    def request(self, path, body=None):
        # No redirects or environment proxies; the target is always loopback.
        conn = HTTPConnection("127.0.0.1", self.port,
                              timeout=4 if path == "/metrics" else self.timeout)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            res = conn.getresponse()
            data = res.read().decode()
            if res.status != 200:
                raise RuntimeError(f"{path}: HTTP {res.status}: {data[:240]}")
            return data if path == "/metrics" else json.loads(data)
        finally:
            conn.close()

    def metrics(self):
        if self.engine == "ollama":
            return {}
        try:
            result = {}
            keys = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc",
                    "num_preemptions_total", "prefix_cache_hits_total", "prefix_cache_queries_total")
            for line in self.request("/metrics").splitlines():
                if not line.startswith("vllm:"):
                    continue
                name = line.split("{")[0].split()[0][5:]
                if name in keys:
                    result[name] = float(line.split()[-1])
            return result
        except (OSError, RuntimeError, ValueError):
            return {}

    def pair(self, number, start):
        begin = time.monotonic()
        rows = []
        for case in ("utterance", "reflection"):
            t = time.monotonic()
            body = payload(self.engine, self.model, case, number, self.threads)
            if self.engine == "ollama":
                data = self.request("/api/generate", body)
                text = data["response"].strip()
                reason = data.get("done_reason")
                n_in, n_out = data["prompt_eval_count"], data["eval_count"]
                stopped = data.get("done") is True and reason == "stop"
            else:
                data = self.request("/v1/completions", body)
                choice = data["choices"][0]
                text, reason = choice["text"].strip(), choice["finish_reason"]
                n_in, n_out = data["usage"]["prompt_tokens"], data["usage"]["completion_tokens"]
                stopped = reason == "stop"
            rows.append(dict(case=case, repeat=number, prompt_sha256=prompt_hash(body["prompt"]),
                             begin=t-start, end=time.monotonic()-start, prompt_eval_count=n_in,
                             eval_count=n_out, done_reason=reason, response=text,
                             valid_output=stopped and valid_output(case, text)))
        return dict(number=number, seconds=time.monotonic()-begin, rows=rows)


def valid(pair):
    return all(r["valid_output"] for r in pair["rows"])


def block(client, width, ids, interval):
    gate = threading.Barrier(width + 1, timeout=15)
    stop = threading.Event()
    samples = []

    def sample():
        while not stop.is_set():
            samples.append(dict(t=time.monotonic(), **client.metrics()))
            stop.wait(interval)

    def worker(i):
        if i < width:
            gate.wait()
        return client.pair(ids[i], start)

    with cf.ThreadPoolExecutor(width + 1) as pool:
        probe = pool.submit(sample)
        try:
            tasks = [pool.submit(worker, i) for i in range(len(ids))]
            start = time.monotonic()
            gate.wait()
            pairs = [task.result() for task in tasks]
            elapsed = time.monotonic() - start
        finally:
            stop.set()
            gate.abort()
        probe.result()
    return dict(width=width, pairs=pairs, elapsed=elapsed, samples=samples,
                final_metrics=client.metrics())


def summary(b):
    times = [p["seconds"] for p in b["pairs"]]
    n = sum(valid(p) for p in b["pairs"])
    tokens = sum(r["eval_count"] for p in b["pairs"] for r in p["rows"])
    def peak(key):
        return max((s[key] for s in b["samples"] if key in s), default=None)
    return dict(width=b["width"], count=len(times), valid=n, elapsed_s=b["elapsed"],
                median_s=st.median(times), p95_s=st.quantiles(times, n=100, method="inclusive")[94]
                if len(times) > 1 else None, pairs_min=n*60/b["elapsed"], output_tokens=tokens,
                tokens_s=tokens/b["elapsed"], peak_running=peak("num_requests_running"),
                peak_waiting=peak("num_requests_waiting"), peak_kv_fraction=peak("kv_cache_usage_perc"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["vllm", "ollama"], default="vllm")
    parser.add_argument("--port", type=int)
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--threads", type=int, help="Ollama num_thread, not client width")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=["sweep64", *BURSTS, "wide256"], default="burst")
    mode.add_argument("--width", type=int, choices=[1, 2, 4, 8, 16, 32, 64, 128, 256], default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-wide", action="store_true", help="required above 8 clients")
    args = parser.parse_args()
    steps = list(plan(args.profile, args.width))
    if max(w for _, w, _ in steps) > 8 and not args.allow_wide:
        parser.error("Check memory and server capacity before adding --allow-wide")
    ollama = args.engine == "ollama"
    if args.threads is not None and (not ollama or args.threads < 1):
        parser.error("--threads requires Ollama and a positive count")
    port = args.port if args.port is not None else (11434 if ollama else 8000)
    if not 1 <= port <= 65535 or args.timeout <= 0:
        parser.error("invalid port or timeout")
    model = args.model or ("gpt-oss:20b" if ollama else "gpt-oss-20b")
    client = Client(args.engine, model, port, args.timeout, args.threads)
    args.out.mkdir(parents=True, exist_ok=False)

    def save(name, row):
        (args.out / name).write_text(json.dumps(row, indent=2)+"\n", encoding="utf-8")

    intervals = [sampling_interval(args.profile, w) for _, w, _ in steps]
    save("settings.json", dict(engine=args.engine, model=model, profile=args.profile,
                               widths=[w for _,w,_ in steps], timeout=args.timeout,
                               threads=args.threads, metrics_interval_s=intervals[0] if len(set(intervals)) == 1 else None,
                               metrics_intervals_s=intervals))
    warm = client.pair(0, time.monotonic())
    save("warm.json", warm)
    if not valid(warm):
        raise SystemExit("Invalid warmup; inspect warm.json. No timed block started.")
    save("initial_metrics.json", client.metrics())
    results = []
    for turn, width, ids in steps:
        b = block(client, width, ids, sampling_interval(args.profile, width))
        report = dict(turn=turn, **summary(b))
        save(f"pass{turn}-{width}.json", dict(**b, summary=report))
        results.append(report)
        print(json.dumps(report), flush=True)
        if report["valid"] == 0:
            raise SystemExit("No valid pairs; stopped.")
    save("summary.json", results)
    if any(r["count"] != r["valid"] for r in results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
