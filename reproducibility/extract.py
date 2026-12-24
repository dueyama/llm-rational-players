"""Author-side export from five input directories and one tensor inventory. No model is loaded."""
import csv
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'data'
MARK = [200007, 200006, 173781, 200005, 17196, 200008]


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def read(base, name):
    return [json.loads(x) for x in (base / (name + '.jsonl')).read_text().splitlines()]


def write(name, rows):
    with (HERE / (name + '.csv')).open('w', newline='') as stream:
        t = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        t.writeheader()
        t.writerows(rows)


def historical(repo, fixtures):
    groups = defaultdict(list)
    with (repo / 'records/deliberative.csv').open() as source:
        for r in csv.DictReader(source):
            groups[r['model'], r['engine'], r['sha']].append(r)
    assert len(groups) == 1856
    rows = []
    for (size, engine, key), trials in sorted(groups.items()):
        trials.sort(key=lambda x: int(x['rep']))
        assert [int(x['rep']) for x in trials] == list(range(1, 6))
        assert len({x['seed'] for x in trials}) == 1
        r = trials[0]
        ids = [t['output_sha'] for t in trials]
        assert all(re.fullmatch('[a-f0-9]{64}', h) for h in ids)
        valid = ''.join(t['choice'] if t['choice'] in ('A','B') and t['status']=='ok'
                        else '-' for t in trials)
        rows.append(dict(model=size, engine=engine, prompt_sha=key, seed=r['seed'],
                         payoff=r['s'], layout=r['condition'], mode=r['mode'],
                         order=r['order'], answers=valid, unique=len(set(ids)),
                         mismatched_pairs=sum(i!=j for i,j in itertools.combinations(ids,2)),
                         cross_pairs=sum(i!=t['output_sha'] for i in ids
                                         for t in groups[size,'vllm',key]) if engine=='ollama' else ''))
    for k, f in fixtures.items():
        if k.startswith('d'):
            assert groups['120','vllm',f['sha']][0]['seed'] == str(f['seed'])
    write('five_pass', rows)


def diagnostics(repo, tensors):
    probes = defaultdict(list)
    for name in ('head','instant-ba-head','instant-no-goal-head'):
        for r in read(repo/'records',name):
            probes[r['model'],r['sha']].append(r)
    out=[]
    for (model,prompt),g in sorted(probes.items()):
        assert len(g)==5 and len({r['seed'] for r in g})==1
        assert all(r['equal']==r['size'] for r in g)
        out.append(dict(model=model,prompt_sha=prompt,
                        distinct_inputs=len({r['hidden_sha256'] for r in g}),
                        fp32_gaps=len({r['fp32'][0]-r['fp32'][1] for r in g})))
    write('projection',out)
    names=('gg','hf','part','tag','values','bad','scale_bad')
    source=json.loads(tensors.read_text())
    write('weights',[{k:x[k] for k in names} for x in source])


def serial(base):
    trials = read(base, 'results')
    checks = iter(read(base, 'checks'))
    probe, full, speed = [], [], []
    for t in trials:
        c = next(checks) if t['diag'] else None
        if c:
            assert all(c[k]==t[k] for k in ('label','phase','fix','rep'))
        info = dict(item=t['label'], phase=t['phase'], ordered=int(t['fix']), rep=t['rep'])
        if t['phase']=='speed':
            if t['label']!='warm':
                speed.append(dict(**info, budget=t['budget'], seconds=t['elapsed']))
        elif t['phase']!='probe':
            if t['budget']==3840:
                assert t['finish']=='stop' and t['ids'][-8:-2]==MARK
                full.append(dict(**info, answer=chr(t['token']+33), length=t['pos']-6,
                                 sequence=digest(t['ids'])))
            else:
                routes, before, used, blocks = c['layers'][0]
                probe.append(dict(**info, answer=chr(t['token']+33), a=t['ab'][0], b=t['ab'][1],
                                  routing=routes, packing=before, used=used, blocks=blocks,
                                  hidden=c['hidden'], logits=c['logits']))
    assert next(checks, None) is None
    assert (len(probe),len(full),len(speed))==(64,42,64)
    write('probes', probe)
    write('serial', full)
    write('latency', speed)

def capped(base):
    rows = []
    for w in read(base,'results'):
        if w['number']==99999 or w['rep']<0:
            continue
        ts = w['replies']
        assert all(len(t['ids'])==w['budget'] for t in ts)
        rows.append(dict(budget=w['budget'],width=w['width'],mode=w['kind'],rep=w['rep'],
                         items='|'.join(w['labels']),
                         wave_ns=max(t['end'] for t in ts)-min(t['start'] for t in ts),
                         sequences='|'.join(digest(t['ids']) for t in ts)))
    assert len(rows)==392
    write('waves', rows)


def natural(servers, fixtures):
    rows, pairs = [], []
    for process,base in enumerate(servers,1):
        schedule = defaultdict(list)
        for req, counts, _ in read(base,'slots'):
            if all('warmup_' in r for r in req):
                continue
            tickets = [re.search(r'w(\d+)s(\d+)n(\d+)g1z',s) for s in req]
            assert len({m[1] for m in tickets})==1
            schedule[int(tickets[0][1])].append(([int(m[2]) for m in tickets],counts))
        for w in read(base,'results'):
            if w['number']==99999:
                continue
            labels = w['labels']
            seq = schedule[w['number']]
            assert seq[0] == (list(range(len(labels))),[len(fixtures[l]['prompt']) for l in labels])
            wave = dict(server=process,cycle=w['rep']+1,width=w['width'],items='|'.join(labels))
            for pos,(label,r) in enumerate(zip(labels,w['replies']),1):
                assert r['prompt']==fixtures[label]['prompt'] and r['cached']==0
                ids = r['ids']
                assert ids[-8:-2]==MARK and ids[-1]==200002 and ids[-2] in (32,33)
                assert r['finish']=='stop' and len(ids)<3840 and r['stop'] is None
                rows.append(dict(**wave,slot=pos,item=label,reasoning_tokens=len(ids)-8,
                                 answer=chr(ids[-2]+33),finish=r['finish'],end_id=ids[-1],
                                 trace=digest(ids[:-8]),sequence=digest(ids),
                                 first128=digest(ids[:128]),schedule=digest(seq)))
            if labels==['d450']*8:
                for i,j in itertools.combinations(range(8),2):
                    a,b = (w['replies'][k]['ids'][:-8] for k in (i,j))
                    first = next(k for k,(x,y) in enumerate(zip(a,b),1) if x!=y)
                    pairs.append(dict(server=process,cycle=wave['cycle'],slot_a=i+1,
                                      slot_b=j+1,first_difference=first))
    assert len(rows)==200 and len(pairs)==112
    write('restart',rows)
    write('splits',pairs)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    repo, order, batch, s1, s2, tensors = map(Path,sys.argv[1:])
    order,batch,s1,s2 = (p/'work/outputs' for p in (order,batch,s1,s2))
    fixtures = json.loads((order/'fixtures.json').read_text())
    assert all(json.loads((p/'fixtures.json').read_text())==fixtures for p in (batch,s1,s2))
    HERE.mkdir(exist_ok=True)
    (HERE/'prompts.json').write_text(json.dumps(fixtures, indent=2)+'\n')
    historical(repo,fixtures)
    diagnostics(repo,tensors)
    serial(order)
    capped(batch)
    natural([s1,s2],fixtures)
