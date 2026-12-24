"""Observational worker: no changes to routing, kernels or request admission."""
import json
from pathlib import Path
import os
from vllm import envs, __version__
from vllm.v1.worker.gpu_worker import Worker


class Observe(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        info=dict(official=bool(envs.VLLM_BATCH_INVARIANT),
                  requested=os.environ["VLLM_BATCH_INVARIANT"],version=__version__,
                  breakable=bool(getattr(envs,'VLLM_USE_BREAKABLE_CUDAGRAPH',False)),
                  dtype=str(self.vllm_config.model_config.dtype),quantization=self.vllm_config.model_config.quantization,
                  scheduler=str(self.vllm_config.scheduler_config.scheduler_cls),
                  graph=str(self.vllm_config.compilation_config.cudagraph_mode))
        out=Path('outputs')
        (out/'runtime.json').write_text(json.dumps(info,indent=2))
        print('MEASURED WORKER CONFIG',info,flush=True)
        original=self.model_runner.prepare_inputs
        history=[]
        def capture(scheduler_output, batch_req_state, *args, **kwargs):
            batch=original(scheduler_output,batch_req_state,*args,**kwargs)
            ids=tuple(batch.req_ids)
            if any("w99999s" in rid for rid in ids):
                with (out/'slots.jsonl').open('a') as s:
                    for line in history:
                        print(json.dumps(line),file=s)
                history.clear()
            elif any('w' in rid and 'g0z' in rid for rid in ids):
                history.append((ids,batch_req_state.num_scheduled_tokens.tolist(),
                                batch_req_state.idx_mapping_np.tolist()))
            return batch
        self.model_runner.prepare_inputs=capture
