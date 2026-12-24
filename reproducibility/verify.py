"""Offline consistency checks. Python 3.10+, no network, models or third-party libraries."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

BASE = Path(__file__).resolve().parent
MODES = ('raw','order','batch','both')
WIDTHS = (2,4,8)


def rows(name):
    with (BASE / 'data' / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def groups(records,*fields):
    d = defaultdict(list)
    for r in records:
        d[tuple(r[k] for k in fields)].append(r)
    return d


def values(rs,field):
    return {r[field] for r in rs}


def baseline():
    src = rows('five_pass')
    assert len(src)==1856
    ans = {}
    for key,rs in groups(src,'model','engine').items():
        assert len(rs)==len(values(rs,'prompt_sha'))==464
        good = [r for r in rs if '-' not in r['answers']]
        ans[key] = (sum(r['unique']=='1' for r in rs),len(good),
                    sum(len(set(r['answers']))==1 for r in good))
        goal = [r for r in rs if r['mode']=='goal' and r['order']=='AB']
        assert len(goal)==116
        if key[1]=='ollama':
            assert sum(int(r['cross_pairs']) for r in goal)==2900
        if key==('120','vllm'):
            assert [r['answers'] for r in good if len(set(r['answers']))>1]==['ABAAA']
            assert sum(int(r['mismatched_pairs']) for r in goal)==1132
            assert all(len(set(r['answers']))==1 for r in goal)
        else:
            assert sum(int(r['mismatched_pairs']) for r in goal)==0
    assert ans=={('20','ollama'):(464,459,459),('20','vllm'):(464,456,456),
                 ('120','ollama'):(464,464,464),('120','vllm'):(0,464,463)}
    prompts=json.loads((BASE/'data/prompts.json').read_text())
    for k,p in prompts.items():
        assert hashlib.sha256(p['text'].encode()).hexdigest()==p['sha']
        assert all(isinstance(i,int) for i in p['prompt'])
        if k.startswith('d'):
            assert any(r['model']=='120' and r['engine']=='vllm' and
                       r['prompt_sha']==p['sha'] and int(r['seed'])==p['seed'] for r in src)
    return ans


def diagnostics():
    w=rows('weights')
    assert len(w)==687 and all(int(r['bad'])==int(r['scale_bad'])==0 for r in w)
    assert sum(int(r['values']) for r in w)==116829156672
    assert sum(int(r['values']) for r in w if r['tag']=='39')==3583180800*32
    print('687 tensors checked: 116,829,156,672 values, 3,583,180,800 scales; no differences.')
    src=groups(rows('projection'),'model')
    assert set(src)=={('20',),('120',)}
    for (size,),rs in src.items():
        assert len(rs)==len(values(rs,'prompt_sha'))==464
        expected='5' if size=='120' else '1'
        assert all(r['distinct_inputs']==r['fp32_gaps']==expected for r in rs)
        print(size+'B: 464/464 prompts with '+expected+' distinct inputs and FP32 gaps in 5 calls')


def serial():
    for (k,),rs in groups(rows('probes'),'item').items():
        assert len(rs)==16 and len(values(rs,'routing'))==1
        for (f,),g in groups(rs,'ordered').items():
            assert len(g)==len(values(g,'packing'))==8
            assert all(len(values(g,x))==(1 if f=='1' else 8) for x in ('used','hidden','logits'))
            dif = [float(r['a'])-float(r['b']) for r in g]
            print('probe',k,f,min(dif),max(dif))
    trials = groups(rows('serial'),'item')
    assert len(trials)==3
    for (k,),rs in trials.items():
        assert [r['phase'] for r in rs]==['raw']*5+['fixed']*5+['back']*2+['again']*2
        assert len(values(rs,'answer'))==1
        for (f,),g in groups(rs,'ordered').items():
            assert len(g)==7 and len(values(g,'sequence'))==(1 if f=='1' else 7)
            ns=[int(r['length']) for r in g]
            print('serial',k,f,min(ns),max(ns),rs[0]['answer'])
    for (n,),g in groups(rows('latency'),'budget').items():
        pairs = groups(g,'item','rep')
        assert len(pairs)==16
        delta = []
        for pair in pairs.values():
            raw,fixed=sorted(pair,key=lambda r:r['ordered'])
            assert (raw['ordered'],fixed['ordered'])==('0','1')
            delta.append(1000*(float(fixed['seconds'])-float(raw['seconds'])))
        print('serial paired median overhead (ms)',n,round(median(delta),3))


def batches():
    waves=rows('waves')
    main=[r for r in waves if int(r['rep'])<16]
    assert len(waves)==392 and len(main)==384
    grouped=groups(main,'budget','width','mode')
    stable,rate={},{}
    prefixes={}
    for r in waves:
        if r['mode']=='both' and r['budget']=='128':
            for i,h in enumerate(r['sequences'].split('|'),1):
                assert prefixes.setdefault((r['items'],i),h)==h
    assert len(prefixes)==50
    for b in (1,128):
        for n in WIDTHS:
            for m in MODES:
                runs=grouped[str(b),str(n),m]
                assert sorted(int(r['rep']) for r in runs)==list(range(16))
                assert all(len(r['sequences'].split('|'))==n and len(set(r['items'].split('|')))==1 for r in runs)
                by_item=groups(runs,'items')
                assert sorted(map(len,by_item.values()))==[4,4,8]
                stable[b,n,m]=sum(len(set(slot))==1 for g in by_item.values()
                                  for slot in zip(*(r['sequences'].split('|') for r in g)))
                rate[b,n,m]=b*n*16*1e9/sum(int(r['wave_ns']) for r in runs)
    for b in (1,128):
        for n in WIDTHS:
            print('tokens, width',b,n,[(m,stable[b,n,m],round(rate[b,n,m],2)) for m in MODES])
            base,fixed=({r['rep']:r for r in grouped[str(b),str(n),m]} for m in ('raw','both'))
            assert all(r['items']==fixed[k]['items'] for k,r in base.items())
            loss=[100*(1-int(r['wave_ns'])/int(fixed[k]['wave_ns'])) for k,r in base.items()]
            print('pooled change %',round(100*(rate[b,n,'both']/rate[b,n,'raw']-1),3),
                  'paired loss % quartiles',[round(x,3) for x in quantiles(loss,method='inclusive')])
        assert [sum(stable[b,n,m] for n in WIDTHS) for m in MODES]==(
            [42]*4 if b==1 else [0,2,0,42])
    for m in MODES:
        # Sort only in this auxiliary test; preserve multiplicities.
        bundles = {g[0]['items'].split('|')[0]:len({tuple(sorted(r['sequences'].split('|')))
                   for r in g}) for g in groups(grouped['128','8',m],'items').values()}
        assert bundles==dict(zip(('d450','d500','d075'),
                           {'raw':[8,4,4],'order':[2,3,1],'batch':[8,4,4],'both':[1,1,1]}[m]))
        print('distinct unordered bundles, width 8',m,bundles)
    mixed=[r for r in waves if int(r['rep'])>=16]
    for (mode,),g in groups(mixed,'mode').items():
        assert len(g)==4
        assert sum(len(set(slot))==1 for slot in zip(*(r['sequences'].split('|') for r in g)))==(
            8 if mode=='both' else 0)
    return stable,rate,prefixes


def restart(prefixes):
    records=rows('restart')
    assert len(records)==200
    cells=groups(records,'items','slot')
    assert len(cells)==50
    rounds={('1','1'),('1','2'),('2','1'),('2','2')}
    for (items,i),g in cells.items():
        assert len(g)==4 and {(r['server'],r['cycle']) for r in g}==rounds
        for key in ('trace','answer','sequence','reasoning_tokens','finish','end_id','schedule'):
            assert len(values(g,key))==1
        assert values(g,'first128')=={prefixes[items,int(i)]}
        assert values(g,'finish')=={'stop'} and values(g,'end_id')=={'200002'}
        assert all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('trace','sequence','schedule') for r in g)
    schedules=groups(records,'items')
    assert len(schedules)==10 and all(len(values(g,'schedule'))==1 for g in schedules.values())
    for g in groups(records,'server','cycle').values():
        assert Counter(r['answer'] for r in g)=={'A':32,'B':18}
    ns=[int(r['reasoning_tokens']) for r in records]
    assert (min(ns),max(ns))==(177,1359)
    eight = [r for r in records if r['items']=='|'.join(['d450']*8)]
    assert len(values(eight,'trace'))==8 and values(eight,'answer')=={'A'}
    assert [int(r['reasoning_tokens']) for r in eight if r['server']==r['cycle']=='1']==[
            426,1359,432,791,290,279,458,323]
    for item,counts in [('d450',(8,8)),('d500',(4,7)),('d075',(7,8))]:
        g=schedules[('|'.join([item]*8),)]
        assert (len(values(g,'first128')),len(values(g,'trace')))==counts
    for (k,),g in groups(records,'item').items():
        assert len(values(g,'answer'))==1
        print('all placements',k,len(g),'distinct traces',len(values(g,'trace')),values(g,'answer'))
    pairs=groups(rows('splits'),'slot_a','slot_b')
    assert len(pairs)==28
    assert all(len(g)==4 and len(values(g,'first_difference'))==1 for g in pairs.values())
    diffs=[int(g[0]['first_difference']) for g in pairs.values()]
    assert Counter(diffs)=={2:15,15:2,28:6,29:2,36:1,39:1,59:1}
    assert max(diffs)<min(int(r['reasoning_tokens']) for r in eight)
    assert (min(diffs),max(diffs))==(2,59) and pairs['2','6'][0]['first_difference']=='29'
    print('28 first differences (token: pairs)',sorted(Counter(diffs).items()))
    return eight


def invariance():
    """Check the separate server-level crossover without pooling the custom controls."""
    runs = rows('bi_runtime')
    assert [r['run'] for r in runs]==['on','off','restart']
    assert values(runs,'revision')=={'b5c939de8f754692c1647ca79fbf85e8c1e70f8a'}
    for r in runs:
        assert (r['version'],r['dtype'],r['quantization'],r['graph'])==(
            '0.35.0','torch.bfloat16','gpt_oss_mxfp4','FULL_DECODE_ONLY')
        assert (r['flag'],r['attention'],r['moe'])==(
            ('0','FLASHINFER','MarlinExperts') if r['run']=='off'
            else ('1','TRITON_ATTN','HummingIndexedExperts'))
    full=rows('bi_natural')
    assert Counter(r['run'] for r in full)=={'on':121,'off':121,'restart':100}
    expected={'d450':('A',320),'d500':('A',384),'d075':('B',219)}
    for r in full:
        items=r['items'].split('|')
        assert len(items)==int(r['width']) and items[int(r['request'])-1]==r['item']
        assert (r['finish'],r['end_id'],r['answer'])==('stop','200002',expected[r['item']][0])
        assert all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('sequence','trace','first128'))
        assert int(r['elapsed_ns'])>0 and 128<=int(r['reasoning_tokens'])<3840-8
        assert bool(r['schedule'])==(len(items)>1)
    parallel=[r for r in full if r['width']!='1']
    enabled=[r for r in full if r['run']!='off']
    serial_ref={}
    for (run,item),g in groups([r for r in full if r['width']=='1'],'run','item').items():
        assert sorted(int(r['rep']) for r in g)==list(range(1,8))
        serial_ref[run,item]=next(r['sequence'] for r in g if r['rep']=='1')
        print('BI serial',run,item,'distinct / 7:',len(values(g,'sequence')))
    assert len(serial_ref)==6
    for (item,),g in groups(enabled,'item').items():
        assert len(values(g,'sequence'))==len(values(g,'trace'))==1
        assert values(g,'reasoning_tokens')=={str(expected[item][1])}
        ordered=[r for r in rows('serial') if r['item']==item and r['ordered']=='1']
        assert (values(g,'sequence')==values(ordered,'sequence'))==(item=='d075')
        print('BI ON including restart',item,len(g),'identical; reasoning tokens',expected[item][1])
    for run in ('off','on','restart'):
        calls=[r for r in parallel if r['run']==run]
        assert len(calls)==100
        cells=groups(calls,'items','request')
        assert len(cells)==50 and all(values(g,'rep')=={'1','2'} for g in cells.values())
        assert sum(len(values(g,'sequence'))==1 for g in cells.values())==(0 if run=='off' else 50)
        assert all(len(values(g,'answer'))==1 for g in cells.values())
        matched=sum(r['sequence']==serial_ref['off' if run=='off' else 'on',r['item']] for r in calls)
        assert matched==(7 if run=='off' else 100)
        print('BI',run,'matching serial reference',matched,'/ 100')
    across=groups([r for r in parallel if r['run']!='restart'],'rep','items','request')
    assert len(across)==100 and all(len(g)==2 for g in across.values())
    assert sum(len(values(g,'sequence'))==1 for g in across.values())==4
    four=[r for r in parallel if r['run']!='off']
    assert all(len(g)==4 for g in groups(four,'items','request').values())
    schedules=groups(four,'items')
    assert len(schedules)==10 and all(len(values(g,'schedule'))>1 for g in schedules.values())
    capped=rows('bi_capped')
    assert len(capped)==264
    rates, times, stops = {}, {}, {}
    by_prompt = {}
    for run in ('off','on'):
        fixed=[r for r in capped if r['run']==run]
        assert len(fixed)==132
        for b in (1,128):
            for n in (1,2,4,8):
                g=[r for r in fixed if int(r['budget'])==b and int(r['width'])==n and int(r['rep'])<=16]
                assert sorted(int(r['rep']) for r in g)==list(range(1,17))
                assert Counter(r['items'] for r in g)=={'|'.join([k]*n):v for k,v in
                                                        [('d450',8),('d500',4),('d075',4)]}
                elapsed=sum(int(r['wave_ns']) for r in g)*1e-9
                if (n,b)==(8,128):
                    assert all(0<int(r['first_rows'])<8 for r in g)
                if (n,b)==(2,1):
                    assert sum(r['first_rows']=='2' for r in g)==(14 if run=='on' else 6)
                rates[run,b,n]=b*n*16/elapsed
                times[run,b,n]=elapsed/16
                print('BI timing',run,b,n,round(rates[run,b,n],3),'tok/s',round(times[run,b,n],6),'s')
        slot=defaultdict(set)
        for r in fixed:
            if r['budget']=='128' and r['width']!='1':
                assert len(r['sequences'].split('|'))==int(r['width'])
                for i,seq in enumerate(r['sequences'].split('|'),1):
                    slot[r['items'],i].add(seq)
        assert len(slot)==50 and sum(len(v)==1 for v in slot.values())==(0 if run=='off' else 50)
        if run=='on':
            assert all(slot[r['items'],int(r['request'])]=={r['first128']} for r in four)
        portions=defaultdict(list)
        for (rep,items),g in groups([r for r in full if r['run']==run],'rep','items').items():
            labels=items.split('|')
            assert len(g)==len(labels) and len(values(g,'schedule'))==1
            kind=len(g) if len(set(labels))==1 else 'mixed'
            last_ns=max(int(r['elapsed_ns']) for r in g)
            if kind==8:
                assert sorted(int(r['request']) for r in g)==list(range(1,9))
                by_prompt[run,labels[0],rep]=last_ns
                lengths=[int(r['reasoning_tokens']) for r in g]
                print('BI wave',run,rep,labels[0],'range',min(lengths),max(lengths))
                assert int(max(g,key=lambda r:int(r['elapsed_ns']))['reasoning_tokens'])==max(lengths)
            portions[kind].append(last_ns*1e-9)
        assert {k:len(v) for k,v in portions.items()}=={1:21,2:6,4:6,8:6,'mixed':2}
        for key,t in portions.items():
            stops[run,key]=sum(t)/len(t)
            print('BI natural',run,key,'mean and individual seconds',round(stops[run,key],4),
                  [round(x,4) for x in t] if key in (8,'mixed') else '')
    # Table 4b: use each group's last reply, not the mean of eight latencies.
    # The first OFF/ON processes each contributed two rounds per prompt.
    assert len(by_prompt)==12
    for item in ('d450','d500','d075'):
        off,on=([by_prompt[run,item,rep] for rep in ('1','2')] for run in ('off','on'))
        assert all((a>b if item=='d450' else a<b) for a,b in zip(on,off))
        print('Table 4b',item,'OFF, ON, ON - OFF (s):',
              f'{sum(off)/2e9:.3f} {sum(on)/2e9:.3f} {(sum(on)-sum(off))/2e9:+.3f}')
    print('Table 4b all OFF, ON, ON - OFF (s):',
          f"{stops['off',8]:.3f} {stops['on',8]:.3f} {stops['on',8]-stops['off',8]:+.3f}")
    probes=groups(rows('bi_probes'),'run','item')
    for run in ('on','off'):
        waves=groups([r for r in parallel if r['run']==run and r['width']=='8'
                      and len(set(r['items'].split('|')))==1],'rep','items')
        longest=[max(int(r['reasoning_tokens']) for r in group) for group in waves.values()]
        assert len(longest)==6
        print('BI mean longest trace',run,sum(longest)/6)
        assert round(sum(longest)/6)==(308 if run=='on' else 611)
    assert len(probes)==8
    for (run,item),g in probes.items():
        assert len(g)==8
        gaps=[float(r['a'])-float(r['b']) for r in g]
        assert (len(set(gaps))==1)==(run=='on')
        assert all(('A' if d>=0 else 'B')==r['answer'] for r,d in zip(g,gaps))
        assert sum(d<0 for d in gaps)==(2 if run=='off' and item=='i575' else 0)
        print('BI immediate',run,item,'A-B',min(gaps),max(gaps),Counter(r['answer'] for r in g))
    return rates,times,stops


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    print('five passes: identical output, all valid, same valid answer',baseline())
    diagnostics()
    serial()
    restart(batches()[2])
    print('Custom controls: 50/50 cells, 200 natural completions; 10/10 scheduling histories match.')
    invariance()
    print('Batch Invariance: 200/200 parallel outputs matched serial; 0/10 identical schedule histories.')
