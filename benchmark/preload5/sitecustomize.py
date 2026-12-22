"""This trial only: interleave file reads and the original GPT-OSS conversion."""
import sys
from importlib.util import find_spec

def install():
    import mlx.core as mx
    load = mx.load

    def first_read(path, *args, **kwargs):
        if str(path).endswith('.safetensors'):
            mx.load = load
            from mlx_lm.models.gpt_oss import Model
            original = Model.sanitize

            def incremental(self, weights):
                if any('gate_proj.weight' in k for k in weights):
                    raise ValueError('Unexpected input weights')
                result = {}
                for i, key in enumerate(list(weights)):
                    if i % 80 == 0:
                        print('Loading tensor', i, file=sys.stderr, flush=True)
                    tensor = weights.pop(key)
                    mx.eval(tensor)
                    changed = original(self, {key: tensor})
                    mx.eval(*changed.values())
                    result.update(changed)
                    del tensor, changed
                    if 'gate_up_proj' in key:
                        mx.clear_cache()
                print('Converted', len(result), file=sys.stderr, flush=True)
                return result

            Model.sanitize = incremental
        return load(path, *args, **kwargs)

    mx.load = first_read

if find_spec('mlx') is not None:
    install()
