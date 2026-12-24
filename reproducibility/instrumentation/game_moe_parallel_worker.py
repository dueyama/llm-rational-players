"""Prefill-only control for parallel requests. Keep timed batch metadata in memory."""
import importlib
import json
import torch
from vllm.v1.worker.gpu_worker import Worker
from game_moe_order_worker import OUT, MODE, canonical

def install():
    mod = importlib.import_module('vllm.model_executor.layers.fused_moe.experts.marlin_moe')
    original = mod.moe_align_block_size
    cache, journal = {}, []
    state = {'mode':None, 'calls':0, 'record':[]}

    def align(top, block, count, *args, **kw):
        ids, exp, padded = original(top, block, count, *args, **kw)
        if top.shape[0] <= 8 or torch.cuda.is_current_stream_capturing():
            return ids, exp, padded
        if state['mode'] is None:
            if not MODE.exists():
                return ids, exp, padded
            state['mode'] = json.loads(MODE.read_text())
        mode = state['mode']
        assert count == 128 and top.shape[1] == 4 and block > 0
        assert mode['length'] <= top.shape[0] <= 1100, (top.shape, mode)
        if not state['calls']:
            journal.append(dict(mode, rows=int(top.shape[0]), block=int(block)))
        assert (journal[-1]['rows'], journal[-1]['block']) == (top.shape[0],block)
        state['calls'] += 1
        used = ids
        if mode['fix']:
            if (ids.numel(), block) not in cache:
                idx = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
                cache[(ids.numel(), block)] = (idx, idx // block)
            used = canonical(ids, exp, padded, top.numel(), block, cache[(ids.numel(), block)])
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
            block = journal[-1]['block']
            for top,ids,used,exp,padded in state['record']:
                p = padded.item()
                assert 0 < p <= ids.numel() and p%block==0
                a,b = ids[:p].tolist(),used[:p].tolist()
                g = exp[:p//block].tolist()
                t = top.flatten().tolist()
                assert sorted(g)==g and sorted(i for i in a if i!=len(t))==list(range(len(t)))
                assert all(i==len(t) or t[i]==g[j//block] for j,i in enumerate(a))
                assert all(i==len(t) or t[i]==g[j//block] for j,i in enumerate(b))
                expected = [a[j] for j in sorted(range(p), key=lambda j:(g[j//block],a[j]))]
                assert b == (expected if mode['fix'] else a)
                assert torch.equal(ids[p:],used[p:])
            journal[-1]['verified'] = 36
            with (OUT/'prefills.jsonl').open('a') as f:
                for entry in journal:
                    print(json.dumps(entry),file=f)
            journal.clear()
        state.update(mode=None,calls=0,record=[])
    return observe


class OrderedWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        observe = install()
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.get_model().logits_processor.register_forward_hook(observe)
