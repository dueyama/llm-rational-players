"""Reduce the three Batch Invariance runs to anonymous, offline-checkable CSVs."""
import json
from collections import defaultdict
from pathlib import Path
import re
import sys

from extract import HERE, MARK, digest, read, write


def completion(info, slot, item, reply, schedule, duration):
    ids = reply['ids']
    assert reply['finish'] == 'stop' and 136 <= len(ids) < 3840
    assert ids[-8:-2] == MARK and ids[-2] in (32, 33) and ids[-1] == 200002
    return dict(**info, request=slot, item=item, reasoning_tokens=len(ids)-8,
                answer={32:'A',33:'B'}[ids[-2]], finish=reply['finish'], end_id=ids[-1],
                trace=digest(ids[:-8]), sequence=digest(ids), first128=digest(ids[:128]),
                schedule=schedule, elapsed_ns=duration)


def export(roots):
    fixtures = json.loads((HERE/'prompts.json').read_text())
    full, capped, probes, engines = [], [], [], []
    command = None
    for folder, phase in zip(roots, ('on','off','restart'), strict=True):
        out = folder/'work/outputs'
        load = lambda key: json.loads((out/(key+'.json')).read_text())
        assert load('fixtures') == fixtures
        audit, runtime = load('audit'), load('runtime')
        assert audit['success'] and audit['closed'] and audit['mode'] == phase
        assert runtime['official'] == (phase != 'off') and runtime['requested'] == audit['requested']
        if command is None:
            command = audit['command']
        assert command == audit['command']
        log = (out/'server.log').read_text()
        def backend(key):
            hits = re.findall(r'\b'+key+r'\s+\|\s+36\s+\|\s+(\w+)',log)
            assert len(hits)==1
            return hits[0]
        engines.append(dict(run=phase,flag=runtime['requested'],version=runtime['version'],
                            revision=load('release')['revision'],dtype=runtime['dtype'],
                            quantization=runtime['quantization'],graph=runtime['graph'],
                            attention=backend('attention'),moe=backend('moe')))
        steps = defaultdict(list)
        for ids,counts,_ in read(out,'slots'):
            tickets = [re.search(r'w(\d+)s(\d+)n(\d+)g0z',x) for x in ids]
            assert len({m[1] for m in tickets}) == 1 and len(tickets) == len(counts)
            steps[int(tickets[0][1])].append(([int(m[2]) for m in tickets],counts))
        records = read(out,'results')
        assert records[-1]['number']==99999
        for r in records[:-1]:
            if r['rep']<0:
                continue
            if 'phase' in r:
                item = r['label']
                assert not r['fix'] and r['cached']==0
                assert (r['sha'],r['seed']) == (fixtures[item]['sha'],fixtures[item]['seed'])
                info = dict(run=phase,rep=r['rep']+1,width=1,items=item)
                ns = round(r['elapsed']*1e9)
                if r['phase']=='instant':
                    assert None not in r['ab'] and len(r['ids'])==1
                    probes.append(dict(run=phase,item=item,rep=r['rep']+1,a=r['ab'][0],b=r['ab'][1],
                                       answer={32:'A',33:'B'}[r['token']]))
                elif r['phase']=='natural':
                    full.append(completion(info,1,item,r,'',ns))
                else:
                    assert r['phase']=='speed' and len(r['ids'])==r['budget']
                    capped.append(dict(**info,budget=r['budget'],wave_ns=ns,
                                       first_rows='',sequences=digest(r['ids'])))
                continue

            replies, labels = r['replies'],r['labels']
            assert len(labels)==r['width']==len(replies) and not r['fix']
            assert r['kind']==('raw' if phase=='off' else 'official')
            assert max(t['start'] for t in replies) < min(t['end'] for t in replies)
            start = min(t['start'] for t in replies)
            history = steps[r['number']]
            assert history
            info = dict(run=phase,rep=r['rep']+1,width=len(labels),items='|'.join(labels))
            if r['budget']==3840:
                schedule = digest(history)
                for idx,(item,t) in enumerate(zip(labels,replies),1):
                    assert t['prompt']==fixtures[item]['prompt'] and t['cached']==0
                    full.append(completion(info,idx,item,t,schedule,t['end']-start))
            else:
                assert all(len(t['ids'])==r['budget'] for t in replies)
                capped.append(dict(**info,budget=r['budget'],wave_ns=max(t['end'] for t in replies)-start,
                                   first_rows=len(history[0][0]),
                                   sequences='|'.join(digest(t['ids']) for t in replies)))
    assert (len(full),len(capped),len(probes))==(342,264,64)
    write('bi_runtime',engines)
    write('bi_natural',full)
    write('bi_capped',capped)
    write('bi_probes',probes)


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=4:
        raise SystemExit('Use python3 -B extract_invariance.py ON OFF RESTART')
    export(list(map(Path,sys.argv[1:])))
