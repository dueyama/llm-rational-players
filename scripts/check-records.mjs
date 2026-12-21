// Offline comparisons with the report extracts. Node 22+. No network or model access.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
const text=f=>readFileSync(new URL('../'+f,import.meta.url),'utf8')
const json=f=>JSON.parse(text(f))
const list=f=>text(f).trim().split(/\r?\n/).map(x=>JSON.parse(x))
const csv=f=>{
  const [h,...rows]=text(f).trim().split(/\r?\n/),fields=h.split(',')
  return rows.map(l=>{
    const v=l.split(',')
    assert.equal(v.length,fields.length)
    return Object.fromEntries(fields.map((k,i)=>[k,v[i]]))
  })
}
function index(a,key){
  const m=new Map(a.map(r=>[key(r),r]))
  assert.equal(m.size,a.length)
  return m
}
const join=keys=>r=>keys.split(' ').map(k=>r[k]).join('/')
const ak=join('model api effort key')
const api=index(csv('records/api.csv'),ak)
const inputs=json('api/prompts.json')
const questions=json('records/choice-prompts.json')
const obs=index(csv('api/observations.csv'),ak)
assert.equal(api.size,3296)
assert.equal(obs.size,api.size)
for(const [k,r] of api){
  const o=obs.get(k)
  for(const field of ['answer','input','output','rt'])assert.equal(r[field],o[field],k+'/'+field)
  assert(inputs[r.key])
  if(r.api==='Responses'){assert.equal(r.status,'completed');continue}
  const c=r.key.split('_')[1]
  assert.equal(+r['p'+c],+o.qC)
  assert(Math.abs(+r.pA + +r.pB - 1)<1e-5)
  assert(questions[r.api][r.key])
}
console.log('Hosted: %s responses verified',api.size)
const ip=csv('records/immediate.csv'),dp=csv('records/deliberative.csv')
const prompts=json('records/local-prompts.json')
assert.equal(ip.length,3480)
assert.equal(dp.length,9280)
const runs=[...ip.map(r=>({...r,mode:'instant'})),...dp]
const cell=join('model engine mode order s condition')
const groups=Map.groupBy(runs,cell)
const agg=index(csv('local/data/20261221-game-reason-goal-by-layout.csv'),cell)
assert.equal(groups.size,agg.size)
for(const [key,a] of groups){
  const b=agg.get(key)
  assert.equal(a.length,5)
  assert.equal(new Set(a.map(r=>r.rep)).size,5)
  assert.equal(new Set(a.map(r=>r.sha)).size,1)
  assert.equal(a.filter(r=>r.choice===b.condition[0]).length,+b.n_C,key)
  assert.equal(a.filter(r=>!r.choice).length,+b.invalid)
  assert.equal(+b.valid+ +b.invalid,5)
  for(const r of a){
    if(r.choice)assert.equal(+r.token,r.choice==='A'?32:33)
    const p=prompts[r.sha]
    assert.equal(createHash('sha256').update(p.text).digest('hex'),r.sha)
    assert.equal(p.ids.length,r.mode==='no_goal'?126:134)
  }
}
console.log('Original local: %s requests in %s groups; %s without a valid final letter',runs.length,groups.size,runs.filter(r=>!r.choice).length)
const hk=join('model order s condition rep')
const v=index(ip.filter(r=>r.engine==='vllm'),hk)
const h=index(list('records/head.jsonl'),hk)
assert.equal(h.size,v.size)
const ties=new Set()
let tied=0,changed=0
for(const [k,p] of h){
  const r=v.get(k)
  assert.equal(p.sha,r.sha)
  assert.deepEqual(p.bf16,[+r.A,+r.B])
  assert.equal(p.winners.bf16.token,+r.token)
  if(p.model!==20)continue
  assert.equal(p.equal,p.size)
  assert.deepEqual(p.rounded,p.bf16)
  if(r.A===r.B){
    assert.equal(p.winners.bf16.ties,2)
    assert.equal(r.token,'32')
    assert.equal(r.choice,'A')
    ties.add(r.sha);tied++
    if(p.fp32[0]<p.fp32[1])changed++
  }
}
assert.deepEqual([ties.size,tied,changed],[15,75,45])
console.log('20B: 15 ties x 5 checks; 75 emitted A, 45 had B ahead in FP32.')
const probe=list('records/probe-250.jsonl')
assert.equal(probe.length,27)
for(const p of probe){
  if(p.bits)assert.deepEqual(p.bits.map(hex=>Buffer.from(hex,'hex').readFloatBE()),[p.A,p.B])
}
console.log('Single-prompt probe: %s records, including two prefix-key controls.',probe.length)

// L7: immediate, AB, no objective. Head projections are not additional requests.
const extra=csv('local/data/immediate-no-goal.csv')
const ep=json('records/instant-no-goal-prompts.json')
const ek=join('model engine order s condition rep')
const original=index(ip,ek)
const addition=index(extra,ek)
const projections=index(list('records/instant-no-goal-head.jsonl'),hk)
assert.equal(addition.size,2320)
assert.equal(projections.size,1160)
assert.equal(new Set(extra.map(r=>r.sha)).size,116)
assert.equal(Object.keys(ep).length,116)
for(const [k,r] of addition){
  const base=original.get(k)
  const p=ep[r.sha]
  assert.equal(r.order,'AB')
  assert.equal(r.seed,base.seed)
  assert.equal(p.text,prompts[base.sha].text.replace('Maximize only your own expected score. ',''))
  assert.equal(createHash('sha256').update(p.text).digest('hex'),r.sha)
  assert.equal(p.ids.length,126)
  assert.equal(r.coop+'_'+r.position,r.condition)
  assert.equal(r.status,'ok')
  assert.equal(+r.cached,0)
  assert.equal(+r.generated,1)
  assert(['A','B'].includes(r.choice))
  assert.equal(+r.token,r.choice==='A'?32:33)
  if(r.engine==='vllm'){
    const head=projections.get(hk(r))
    assert.equal(head.sha,r.sha)
    assert.equal(head.seed,+r.seed)
    assert.deepEqual(head.bf16,[+r.A,+r.B])
    assert.deepEqual(head.rounded,head.bf16)
    assert.equal(head.winners.bf16.token,+r.token)
  }
}
const combined=[...runs,...extra.map(r=>({...r,mode:'instant_no_goal'}))]
assert.equal(combined.length,15080)
assert.equal(Map.groupBy(combined,cell).size,3016)
console.log('Before BA completion: 15,080 requests in 3,016 groups, including 2,320 additional immediate responses.')

// L8 completes BA. Compare each prompt and each recorded seed with its AB counterpart.
const ba=csv('local/data/immediate-ba-fill.csv')
const bp=json('records/instant-ba-prompts.json')
const bk=join('model mode order s condition rep')
const bh=index(list('records/instant-ba-head.jsonl'),bk)
assert.equal(bh.size,1740)
assert.equal(Object.keys(bp).length,232)
assert.equal(ba.length,3480)
for(const r of ba){
  const a={...r,order:'AB'}
  assert.equal(r.order,'BA')
  const ab=r.mode==='instant'?original.get(ek(a)):addition.get(ek(a))
  const ref=(r.mode==='instant'?prompts:ep)[ab.sha]
  const p=bp[r.sha]
  assert.equal(ab.seed,r.seed)
  assert.equal(p.text,ref.text.replace('single letter A or B.', 'single letter B or A.'))
  assert.equal(createHash('sha256').update(p.text).digest('hex'),r.sha)
  const ids=ref.ids.slice()
  assert.deepEqual(ids.splice(ids.length-10,3,418,503,355),[355,503,418])
  assert.deepEqual(p.ids,ids)
  assert.equal(r.coop+'_'+r.position,r.condition)
  assert.equal(+r.cached,0)
  assert.equal(+r.generated,1)
  assert.equal(r.choice,({'32':'A','33':'B'})[r.token]??'')
  if(r.engine==='vllm'){
    const head=bh.get(bk(r))
    assert.equal(head.sha,r.sha)
    assert.equal(head.seed,+r.seed)
    for(const [i,x] of [r.A,r.B].entries())if(x!=='')assert.equal(head.bf16[i],+x)
    assert.deepEqual(head.rounded,head.bf16)
    assert.equal(head.winners.bf16.token,+r.token)
    assert.equal(head.winners.fp32.token,+r.fp32_leader)
    assert.equal(head.fp32[0]-head.fp32[1],+r.fp32_gap)
  }
}
const full=combined.concat(ba)
assert.equal(index(full,join('model engine mode order s condition rep')).size,18560)
const allGroups=Map.groupBy(full,cell)
assert.equal(allGroups.size,3712)
for(const group of allGroups.values())assert.deepEqual(group.map(r=>+r.rep).sort(),[1,2,3,4,5])
console.log('Complete local design: 18,560 requests, 3,712 five-pass groups; missing:',full.filter(r=>!r.choice).length)
