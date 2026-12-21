"""Read-only equality check of the two pinned gpt-oss-20b weight sets."""
import argparse
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import sys
from collections import Counter

HF_HASHES = {
    "model-00000-of-00002.safetensors": "16d0f997dcfc4462089d536bffe51b4bcea2f872f5c430be09ef8ed392312427",
    "model-00001-of-00002.safetensors": "4fbe328ab445455d6f58dc73852b85873bd626986310abd91cd4d2ce3245eaea",
    "model-00002-of-00002.safetensors": "a18106b209e9ab35c3406db4f6f12a927364a058b21e9d1373d682e20674b303",
    "model.safetensors.index.json": "0e085b977c4c9942f85938828e8c989ed7d5cdabf852e4da6a67c116cd502cd1"
}
BLOB = 'e7b273f9636059a689e3ddcab3716e4f65abe0143ac978e46673ad0e52d09efb'


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def gguf(f):
    def read(fmt):
        return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))

    def string():
        return f.read(read('Q')[0]).decode()

    types = 'BbHhIif?xxQqd'
    check(f.read(4) == b'GGUF' and read('I') == (3,), 'GGUF version')
    count, nkv = read('QQ')
    meta = {}
    for _ in range(nkv):
        name = string()
        kind, = read('I')
        if kind == 9:
            tag, size = read('IQ')
            if tag == 8:
                for i in range(size):
                    f.seek(read('Q')[0], 1)
            else:
                check(tag != 9, name)
                f.seek(size * struct.calcsize('<'+types[tag]), 1)
        else:
            meta[name] = string() if kind == 8 else read(types[kind])[0]
    info = {}
    for _ in range(count):
        name = string()
        shape = read('Q'*read('I')[0])[::-1]
        tag, off = read('IQ')
        info[name] = (shape, tag, off)
    check(count == len(info) == 459, count)
    align = meta.get('general.alignment', 32)
    start = (f.tell()+align-1)//align*align
    return meta, {k:(s,t,start+p) for k,(s,t,p) in info.items()}


def targets(name):
    if not name.startswith('blk.'):
        return {'output.weight':'lm_head.weight', 'token_embd.weight':'model.embed_tokens.weight',
                'output_norm.weight':'model.norm.weight'}[name], None
    _, layer, field = name.split('.',2)
    kind, _, suffix = field.partition('.')
    base = 'model.layers.'+layer+'.'
    if kind == 'attn_sinks' and suffix in ('', 'weight'):
        return base+'self_attn.sinks', None
    if kind.endswith('_exps'):
        part = kind.split('_')[1]
        stem = 'down' if part == 'down' else 'gate_up'
        return (base+'mlp.experts.'+stem+'_proj_'+('blocks' if suffix == 'weight' else 'bias'),
                {'gate':0, 'up':1, 'down':None}[part])
    stem = {'attn_norm':'input_layernorm', 'ffn_norm':'post_attention_layernorm',
            'attn_q':'self_attn.q_proj', 'attn_k':'self_attn.k_proj',
            'attn_v':'self_attn.v_proj', 'attn_out':'self_attn.o_proj',
            'ffn_gate_inp':'mlp.router'}[kind]
    return base+stem+'.'+suffix, None


def compare(folder, gguf_path, output):
    import numpy as np
    out = {'files': {}, 'numpy': np.__version__}
    files = {folder / name: sha for name, sha in HF_HASHES.items()}
    files[gguf_path] = BLOB
    check(len(files) == 5, 'GGUF and Safetensors paths must be distinct')
    stats = {p: p.stat() for p in files}
    # Check the pinned inputs before parsing either format.
    for path, expected in files.items():
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        check(actual == expected, f'SHA-256 mismatch: {path.name} (expected {expected}, got {actual})')
        out['files']['gguf' if path == gguf_path else path.name] = actual
        print('digest OK', path.name, flush=True)
    index_path = folder / 'model.safetensors.index.json'
    index = json.loads(index_path.read_bytes())
    shards = set(index['weight_map'].values())
    check(shards == set(HF_HASHES) - {index_path.name}, 'unexpected shard list')
    hf = {}
    for path in files:
        if path == index_path:
            continue
        with path.open('rb') as stream:
            data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        if path == gguf_path:
            blob = data
            meta, gg = gguf(blob)
            out['gguf'] = {k:v for k,v in meta.items() if not k.startswith('tokenizer.')}
        else:
            size, = struct.unpack('<Q', data.read(8))
            for k,v in json.loads(data.read(size)).items():
                if k == '__metadata__':
                    continue
                check(k not in hf and index['weight_map'][k] == path.name, k)
                a,b = v['data_offsets']
                t = {'BF16':'<u2','U8':'u1','F32':'<u4'}[v['dtype']]
                hf[k] = np.ndarray(v['shape'], t, data, 8+size+a)
                check(hf[k].nbytes == b-a, k)
    check(set(hf) == set(index['weight_map']), 'index')
    check(sum(x.nbytes for x in hf.values()) == index['metadata']['total_size'], 'size')
    out.update(hf_count=len(hf), gg_count=len(gg))
    print('tensors',len(hf),len(gg),flush=True)
    used = Counter()
    rows = []
    for name,(shape,tag,off) in sorted(gg.items(),key=lambda x:x[1][2]):
        key, part = targets(name)
        def sliced(k):
            x = hf[k]
            used[k] += x.size if part is None else x[:,part::2].size
            return x if part is None else x[:,part::2]
        x = sliced(key)
        row = dict(gg=name,hf=key,part=part,tag=tag,values=math.prod(shape),bad=0,scale_bad=0)
        if tag == 39:
            check(key.endswith('_blocks') and shape[-1]%32 == 0, name)
            scales = sliced(key[:-6]+'scales')
            dims = (*shape[:-1],shape[-1]//32)
            check(scales.shape == dims and x.shape == (*dims,16), (name,x.shape,dims))
            packed = np.ndarray((*dims,17),'u1',blob,off)
            for i,block in enumerate(packed):
                row['scale_bad'] += int(np.count_nonzero(block[...,0] != scales[i]))
                # Restore HF's adjacent low/high nibbles from ggml's two half-blocks.
                u,v = block[...,1::2],block[...,2::2]
                decoded = np.empty_like(x[i])
                decoded[...,:8] = (u & 15) | (v << 4)
                decoded[...,8:] = (u >> 4) | (v & 240)
                diff = decoded ^ x[i]
                row['bad'] += int(np.count_nonzero(diff & 15)+np.count_nonzero(diff >> 4))
        else:
            check(x.shape == shape and tag in (0,30), (name,shape,x.shape,tag))
            y = np.ndarray(shape, '<u4' if tag == 0 else '<u2', blob,off)
            if x.dtype != y.dtype:
                check(x.dtype.itemsize == 2 and tag == 0, name)
                x = x.astype('<u4') << 16
            for i in range(0,len(y),1024):
                row['bad'] += int(np.count_nonzero(x[i:i+1024] != y[i:i+1024]))
        rows.append(row)
        if len(rows)%50 == 0 or ((row['bad'] or row['scale_bad']) and len(rows)<20):
            print(len(rows),row,flush=True)
    check(used == Counter({k:v.size for k,v in hf.items()}), 'coverage')
    out['types'] = Counter(r['tag'] for r in rows)
    for field in ('bad','scale_bad','values'):
        out[field] = sum(r[field] for r in rows)
    out['scales'] = sum(r['values']//32 for r in rows if r['tag']==39)
    out['mismatched_tensors'] = sum(bool(r['bad'] or r['scale_bad']) for r in rows)
    print('compared',out['values'],'bad',out['bad'],'scales bad',out['scale_bad'],flush=True)
    for path, before in stats.items():
        after = path.stat()
        check((after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns),
              f'input changed during comparison: {path.name}')
    check((out['values'], out['scales']) == (20914757184, 597196800), 'unexpected counts')
    out['equal'] = not out['mismatched_tensors']
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for filename, payload in [('tensors.json', rows), ('complete.json', out)]:
        (output / filename).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print('equal:', out['equal'], 'results:', output)
    return out['equal']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hf-dir', type=Path, required=True, help='directory with index and three shards')
    parser.add_argument('--gguf', type=Path, required=True, help='Ollama MXFP4 model blob')
    parser.add_argument('--out', type=Path, required=True, help='new directory for the two JSON files')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must not already exist')
    try:
        return 0 if compare(args.hf_dir, args.gguf, args.out) else 1
    except (OSError, ValueError, ImportError, KeyError, struct.error) as exc:
        print(f'Check failed: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
