"""Job-only vLLM worker, no modification to the installed package."""
import hashlib
import importlib
import json
from pathlib import Path
import torch
from vllm.v1.worker.gpu_worker import Worker

OUT = Path('outputs').resolve()
MODE = OUT / 'request.json'


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def canonical(ids, experts, padded, n, block, positions):
    # Preserve every expert region, padding and inactive tail. Active padding = n.
    idx, block_idx = positions
    group = torch.index_select(experts, 0, block_idx)
    keys = torch.where(idx < padded, group * (n+1) + ids, 2147483647)
    order = torch.argsort(keys)
    return torch.where(idx < padded, torch.index_select(ids, 0, order), ids)


def install():
    mod = importlib.import_module('vllm.model_executor.layers.fused_moe.experts.marlin_moe')
    original = mod.moe_align_block_size
    cache = {}
    state = {'mode':None, 'calls':0, 'record':[]}

    def align(top, block, count, *args, **kw):
        ids, exp, padded = original(top, block, count, *args, **kw)
        if top.shape[0] <= 1 or torch.cuda.is_current_stream_capturing():
            return ids, exp, padded
        if state['mode'] is None:
            if not MODE.exists():
                return ids, exp, padded
            state['mode'] = json.loads(MODE.read_text())
        mode = state['mode']
        assert count == 128 and top.shape[1] == 4 and block == 8
        assert mode['length'] <= top.shape[0] <= 160, (top.shape, mode)
        state['calls'] += 1
        used = ids
        if mode['fix']:
            if ids.numel() not in cache:
                idx = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
                cache[ids.numel()] = (idx, idx // block)
            used = canonical(ids, exp, padded, top.numel(), block, cache[ids.numel()])
        if mode['diag']:
            state['record'].append(tuple(x.clone() for x in (top,ids,used,exp,padded)))
        return used, exp, padded
    mod.moe_align_block_size = align

    def observe(layer, inputs, output):
        if state['mode'] is None or torch.cuda.is_current_stream_capturing():
            return
        mode = state['mode']
        assert state['calls']==36
        if mode['diag']:
            h = inputs[1]
            assert h.shape == (1,2880) and h.dtype == torch.bfloat16
            info = dict(mode, rows=state['record'][0][0].shape[0], hidden=digest(h), logits=digest(output), ab=output[0,32:34].tolist(), layers=[])
            for top,ids,used,exp,padded in state['record']:
                p = padded.item()
                assert 0 < p <= ids.numel() and p%8==0
                a,b = ids[:p].tolist(),used[:p].tolist()
                g = exp[:p//8].tolist()
                t = top.flatten().tolist()
                assert sorted(g)==g and sorted(i for i in a if i!=len(t))==list(range(len(t)))
                assert all(i==len(t) or t[i]==g[j//8] for j,i in enumerate(a))
                assert all(i==len(t) or t[i]==g[j//8] for j,i in enumerate(b))
                expected = [a[j] for j in sorted(range(p), key=lambda j:(g[j//8],a[j]))]
                assert b == (expected if mode['fix'] else a)
                assert torch.equal(ids[p:],used[p:])
                info['layers'].append([digest(top),digest(ids[:p]),digest(used[:p]),digest(exp[:p//8])])
            with (OUT/'checks.jsonl').open('a') as f:
                print(json.dumps(info),file=f)
        state.update(mode=None,calls=0,record=[])
    return observe


class OrderedWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        observe = install()
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.get_model().logits_processor.register_forward_hook(observe)
