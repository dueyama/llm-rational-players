"""Observe a normal BF16 projection, recompute the same rows with FP32 output."""
import hashlib
import json
import os
from pathlib import Path

import torch
from vllm.v1.worker.gpu_worker import Worker


def observe(layer, inputs, output):
    if torch.cuda.is_current_stream_capturing():
        return
    dest = Path(os.environ['GAME_PAIR_DIR'])
    if not (dest/'armed').exists():
        return
    head, h = inputs[:2]
    assert h.shape == (1,2880) and h.dtype == head.weight.dtype == torch.bfloat16
    assert layer.scale == 1 and layer.soft_cap is None and output.dtype == torch.bfloat16
    assert len(inputs) < 3 or inputs[2] is None
    wide = torch.mm(h, head.weight.t(), out_dtype=torch.float32)
    rounded = wide.to(torch.bfloat16)
    # Full-vocabulary comparisons, recording only summary counts and A/B.
    same = (output == rounded[:, :output.shape[1]])
    def winner(values):
        v = values[0,:output.shape[1]]
        return dict(token=int(v.argmax().item()), ties=int((v==v.max()).sum().item()),
                    finite=bool(torch.isfinite(v).all().item()))
    row = dict(hidden_dtype=str(h.dtype), weight_dtype=str(head.weight.dtype),
               winners=dict(bf16=winner(output),fp32=winner(wide),rounded=winner(rounded)),
               hidden_sha256=hashlib.sha256(h.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
               original=str(output.dtype), comparison=str(wide.dtype),
               bf16=output[0,32:34].tolist(), fp32=wide[0,32:34].tolist(),
               rounded=rounded[0,32:34].tolist(), size=output.shape[1],
               equal=int(same.sum().item()))
    with (dest/'pairs.jsonl').open('a') as f:
        print(json.dumps(row),file=f)


class PairedWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.get_model().logits_processor.register_forward_hook(observe)
