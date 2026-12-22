"""Offline tests; no model, sockets or external dependencies."""
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import run


class WorkloadTests(unittest.TestCase):
    def test_plan(self):
        plan = list(run.plan("sweep64", 1))
        self.assertEqual([w for _, w, _ in plan], [8,16,32,64,64,32,16,8])
        for i, (_, _, ids) in enumerate(plan):
            base = (i // 4) * 64
            self.assertEqual(list(ids), list(range(base+1, base+65)))
        self.assertEqual(list(run.plan("book8-kv192", 1)), [(0, w, range(1, w + 1)) for w in (1, 2, 4, 8)])
        self.assertEqual(list(run.plan("book16-kv192", 1)), list(run.plan("book16", 1)))
        self.assertEqual(list(run.plan("book16", 1)), [(0, w, range(1, w + 1)) for w in (1, 2, 4, 8, 16)])
        self.assertEqual(list(run.plan("metal64", 1)),
                         [(0, w, range(1, w + 1)) for w in (8, 16, 32, 64)])
        self.assertEqual(list(run.plan("burst",128)), [(0,128,range(1,129))])

    def test_fixed_limit(self):
        small = list(run.plan("fixed64", 1))
        large = list(run.plan("fixed256", 1))
        self.assertEqual(small, large[:7])
        self.assertEqual(large, [(0, 2**i, range(1, 2**i+1)) for i in range(9)])
        for profile, steps in (("fixed64", small), ("fixed256", large)):
            for _, w, ids in steps:
                self.assertEqual(run.sampling_interval(profile, w), 0.1 if w < 8 else 0.5)
        self.assertEqual(run.sampling_interval("metal64", 8), 0.5)
        self.assertEqual(run.sampling_interval("wide256", 128), 0.1)

    def test_cross_device_coverage(self):
        # The shared comparison must start at one job on every machine.
        base = Path(__file__).parent
        with (base / "reference.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for device, profile in (("RTX", "fixed256"), ("RTX", "fixed64"),
                                ("M1 Max", "fixed64"), ("M4", "fixed64")):
            with self.subTest(device=device, profile=profile):
                selected = [r for r in rows if (r["device"], r["profile"]) == (device, profile)]
                observed = [(int(r["turn"]), int(r["width"]), int(r["count"])) for r in selected]
                expected = [(t, w, len(ids)) for t, w, ids in run.plan(profile, 1)]
                self.assertEqual(sorted(observed), expected)
                for r in selected:
                    self.assertEqual(float(r["peak_running"]), int(r["width"]))
                    rate = 60 * int(r["valid"]) / float(r["elapsed_s"])
                    self.assertAlmostEqual(rate, float(r["pairs_min"]), places=5)

    def test_wide(self):
        first, second, together = run.plan("wide256", 1)
        self.assertEqual([first[:2],second[:2],together[:2]], [(0,128),(1,128),(0,256)])
        self.assertEqual(list(first[2])+list(second[2]), list(together[2]))
        self.assertEqual(list(together[2]), list(range(1,257)))
        o = run.payload("ollama", "gpt-oss:20b", "reflection", 256, 8)
        self.assertEqual(o["options"]["num_thread"], 8)

    def test_payloads(self):
        v = run.payload("vllm", "gpt-oss-20b", "utterance", 1)
        o = run.payload("ollama", "gpt-oss:20b", "utterance", 1)
        self.assertEqual(v["prompt"], o["prompt"])
        self.assertEqual(run.prompt_hash(v["prompt"]),
                         "e9b2d966774a4cea13091beec8bb1d29d6a8bc881f6cada47257ef500b432eb2")
        self.assertEqual(v["seed"], 930100151)
        self.assertEqual(o["options"]["seed"], v["seed"])
        self.assertFalse(v["add_special_tokens"])
        self.assertTrue(o["raw"])
        self.assertFalse(o["think"])

    def test_blocks(self):
        for engine in ("vllm", "ollama"):
            client = run.Client(engine, "test", 1, 2)
            def fake(path, body=None):
                if path == "/metrics":
                    return 'vllm:num_requests_running{model_name="test"} 2'
                text = json.dumps(dict(role_gap_concern=2, current_commitment=3,
                    switch_responsibility=1, affect_delta=0, reason="test", memory_note="test"))
                if path == "/api/generate":
                    return dict(done=True, done_reason="stop", response=text,
                                prompt_eval_count=10, eval_count=5)
                return dict(choices=[dict(text=text, finish_reason="stop")],
                            usage=dict(prompt_tokens=10, completion_tokens=5))
            with patch.object(client, "request", fake):
                b = run.block(client, 2, [1,2,3,4], 0.01)
            self.assertEqual(run.summary(b)["valid"], 4)
            self.assertEqual(run.summary(b)["output_tokens"], 40)
            self.assertEqual(run.summary(b)["peak_running"], 2 if engine == "vllm" else None)
            self.assertFalse(run.valid_output("reflection", "{}"))
            b["pairs"][0]["rows"][1]["valid_output"] = False
            self.assertEqual(run.summary(b)["valid"], 3)


if __name__ == "__main__":
    unittest.main()
