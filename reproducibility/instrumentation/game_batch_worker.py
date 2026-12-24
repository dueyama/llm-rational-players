"""Record actual model input slots, including the decode steps, with no tensor sync."""
import json
from game_moe_parallel_worker import OrderedWorker, OUT

class SlotWorker(OrderedWorker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        prepare = self.model_runner.prepare_inputs
        history = []
        def traced(scheduler_output, batch_req_state, *args, **kwargs):
            s = batch_req_state
            batch = prepare(scheduler_output, s, *args, **kwargs)
            ids = tuple(batch.req_ids)
            if any("w99999s" in rid for rid in ids):
                with (OUT/"slots.jsonl").open("a") as stream:
                    for entry in history:
                        print(json.dumps(entry),file=stream)
                history.clear()
            else:
                history.append((ids, s.num_scheduled_tokens.tolist(),s.idx_mapping_np.tolist()))
            return batch
        self.model_runner.prepare_inputs = traced
