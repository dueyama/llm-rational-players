// Offline reanalysis, Node 20+. No dependencies or network access.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const read = name => {
  const lines=readFileSync(new URL('./data/'+name,import.meta.url),'utf8').trim().split(/\r?\n/)
  const sep=name.endsWith('.tsv')?'\t':','
  const fields=lines.shift().split(sep)
  return lines.map(l=>{
    assert(!l.includes('"'))
    const v=l.split(sep)
    assert.equal(v.length,fields.length)
    return Object.fromEntries(fields.map((f,i)=>[f,v[i]]))
  })
}
const [small,large,words,local]=["20261220-game-ollama-four.csv","20261220-game-120b-four.csv","20261220-game-120b-reply-ba.csv","20261221-game-reason-goal-by-layout.csv"].map(read)
const count=(a,f)=>a.filter(f).length
const sum=(a,f)=>a.reduce((s,r)=>s+Number(f(r)),0)
const group=(a,f)=>[...new Set(a.map(f))].map(k=>[k,a.filter(r=>f(r)===k)])
const pairs=(a,keys,field,f)=>{
  const g=group(a,x=>keys.filter(k=>k!==field).map(k=>x[k]).join('/'))
  assert(g.every(([,b])=>b.length===2 && b[0][field]!==b[1][field]))
  return [count(g,([,b])=>f(b[0])!==f(b[1])),g.length].join('/')
}
const diff=r=>r.ollama!==r.vllm
const alt=r=>r.ollama!==r.vllm_fp32_top
console.log('disagree, both untied, FP32 changed, resolved, introduced, remaining',
  ...[diff,r=>diff(r)&&!+r.vllm_tied&&!+r.ollama_tied,r=>r.vllm!==r.vllm_fp32_top,
  r=>diff(r)&&!alt(r),r=>!diff(r)&&alt(r),alt].map(f=>count(small,f)))
for(const [name,a] of [['20B',small],['120B',large]]){
  assert.equal(a.length,116)
  for(const e of ['ollama','vllm']){
    const f=x=>x[e]===x.coop
    console.log('A, upper, C, row flips, letter flips',name,e,count(a,r=>r[e]==='A'),
      count(a,x=>f(x)===(x.position==='top')),count(a,f),
      ...['position','coop'].map(k=>pairs(a,['s','position','coop'],k,f)))
  }
}
for(const [k,a] of group(words,r=>r.engine+'/'+r.order))
  console.log('120B: B answers by layout',k,group(a,x=>x.condition).map(([l,b])=>[l,sum(b,x=>x.n_B)]))
assert.equal(local.length,2552)
assert.equal(new Set(local.map(x=>[x.model,x.engine,x.mode,x.order,x.s,x.condition].join('/'))).size,2552)
assert(local.every(x=>+x.valid + +x.invalid===5&&+x.n_C<=+x.valid))
const extra=read('immediate-no-goal.csv')
assert.equal(extra.length,2320)
for(const [,a] of group(extra, r=>[r.model,r.engine,r.s,r.condition].join('/'))){
  const {model,engine,order,s,condition}=a[0]
  assert.equal(order,'AB')
  assert.deepEqual(a.map(x=>+x.rep).sort(),[1,2,3,4,5])
  assert(a.every(x=>x.order==='AB'&&x.status==='ok'&&['A','B'].includes(x.choice)&&+x.cached===0))
  local.push({model,engine,order,s,condition,mode:'instant_no_goal',n_C:count(a,r=>r.choice===condition[0]),valid:5,invalid:0})
}
assert.equal(local.length,3016)
const ba=read('immediate-ba-fill.csv')
assert.equal(ba.length,3480)
for(const [,a] of group(ba, r=>[r.model,r.engine,r.mode,r.s,r.condition].join('/'))){
  const {model,engine,order,s,condition,mode}=a[0]
  assert.deepEqual(a.map(x=>+x.rep).sort(),[1,2,3,4,5])
  assert(a.every(x=>x.order==='BA'&&+x.cached===0&&x.coop===condition[0]&&+x.generated===1))
  assert(mode==='instant_no_goal'||(model==='20'&&mode==='instant'))
  const valid=count(a,x=>['A','B'].includes(x.choice))
  local.push({model,engine,order,s,condition,mode,n_C:count(a,r=>r.choice===condition[0]),valid,invalid:5-valid})
}
const layoutKey=r=>[r.model,r.engine,r.mode,r.order,r.s,r.condition].join('/')
assert.equal(new Set(local.map(layoutKey)).size,3712)
assert.equal(local.length,3712)
for(const [k,a] of group(local,r=>r.model+'/'+r.engine+'/'+r.mode)){
  const paired=group(a,r=>r.s+'/'+r.condition)
  assert.equal(paired.length,116)
  assert(paired.every(([,b])=>b.length===2&&b[0].order!==b[1].order))
  const stable=paired.filter(([,b])=>b.every(x=>+x.valid===5&&[0,5].includes(+x.n_C)))
  const changed=stable.filter(([,b])=>+b[0].n_C!==+b[1].n_C)
  console.log('AB vs BA stable questions',k,changed.length+'/'+stable.length,group(changed,([,b])=>b[0].condition).map(([l,g])=>l+':'+g.length).join(' '))
}
for(const [k,a] of group(local.filter(x=>x.order==='BA'),r=>r.model+'/'+r.engine+'/'+r.mode)){
  const A=sum(a,r=>r.condition[0]==='A'?+r.n_C:r.valid-r.n_C)
  console.log('BA choices of A',k,A+'/'+sum(a,r=>r.valid))
}
for(const [k,a] of group(local.filter(x=>x.order==='AB'),r=>r.model+'/'+r.engine)){
  for(const [before,after] of [['instant','instant_no_goal'],['goal','no_goal']]){
    const stable=r=>+r.valid===5&&[0,5].includes(+r.n_C)
    const rows=a.filter(r=>r.mode===before&&stable(r))
    const pairs=rows.map(r=>[r,a.find(b=>b.mode===after&&r.s===b.s&&r.condition===b.condition)]).filter(([,b])=>stable(b))
    const changes=pairs.filter(([r,b])=>+r.n_C!==+b.n_C)
    const gains=count(changes,([,r])=>+r.s!==3&&(+r.s>3)===(+r.n_C===5))
    console.log('Removing objective: protocol, stable, changed, gains, changes at 3',k,before,pairs.length,changes.length,gains,count(changes,([r])=>+r.s===3))
  }
}
const matches=x=>x.s<3?x.valid-x.n_C:+x.n_C
for(const [k,a] of group(local,x=>[x.model,x.engine,x.order,x.mode].join('/'))){
  assert.equal(a.length,116)
  const parts=[a.filter(x=>+x.s<3),a.filter(x=>+x.s>3),a.filter(x=>+x.s!==3)]
  console.log('below, above, pooled, invalid incl. ties',k,...parts.map(b=>sum(b,matches)+'/'+sum(b,x=>x.valid)),sum(a,x=>x.invalid))
}
console.log('empty, mixed cells',count(local,r=>!+r.valid),count(local,r=>+r.n_C>0&&+r.n_C<+r.valid))
for(const [k,a] of group(local.filter(x=>x.order==='AB'&&+x.s!==3),r=>r.model+'/'+r.engine)){
  const b=a.filter(r=>r.mode==='goal'&&+r.valid===5)
  const transition={gain:0,loss:0,stable_match:0,stable_miss:0}
  for(const r of b){
    const p=a.find(x=>x.s===r.s&&x.condition===r.condition&&x.mode==='instant')
    assert(+p.valid===5 && [0,5].includes(matches(p))&&[0,5].includes(matches(r)))
    transition[matches(p)?(matches(r)?'stable_match':'loss'):(matches(r)?'gain':'stable_miss')]++
  }
  console.log('paired questions',k,b.length,transition)
}
for(const x of read('single-prompt.csv')) console.log(x.condition,(x.logit_A-x.logit_B).toFixed(6))
const smallExtra=extra.filter(r=>r.model==='20')
const paired=group(smallExtra,r=>r.s+'/'+r.condition)
assert.equal(paired.length,116)
for(const near of [true,false]){
  const selected=paired.filter(([,a])=>(Math.abs(+a[0].s-3)<=0.5)===near)
  const different=selected.filter(([,a])=>{
    const engines=group(a,r=>r.engine)
    assert.equal(engines.length,2)
    assert(engines.every(([,b])=>b.length===5&&new Set(b.map(x=>x.choice)).size===1))
    return new Set(a.map(r=>r.choice)).size>1
  })
  assert(different.every(([,a])=>a[0].condition==='B_bottom'))
  console.log('Immediate 20B without objective, engine differences',near?'2.50–3.50':'outside',different.length+'/'+selected.length)
}
for(const [engine,a] of group(extra.filter(r=>r.model==='120'),r=>r.engine)){
  console.log('Immediate 120B without objective, A',engine,count(a,x=>x.choice==='A')+'/'+a.length)
  for(const [k,b] of group(a,r=>r.s+'/'+r.condition)){
    if(new Set(b.map(r=>r.choice)).size>1)
      console.log('Mixed responses',k,b.sort((x,y)=>x.rep-y.rep).map(x=>[x.choice,+x.A- +x.B]))
  }
}
for(const mode of ['instant','instant_no_goal']){
  const rows=ba.filter(x=>x.model==='20'&&x.engine==='vllm'&&x.mode===mode)
  const ties=rows.filter(x=>x.A!==''&&x.B!==''&&+x.A===+x.B)
  const reversed=ties.filter(x=>+x.fp32_gap<0)
  assert(ties.every(x=>x.choice==='A'))
  assert.equal(ties.length,rows.filter(x=>x.choice==='A').length)
  console.log('20B BA, A/B ties and FP32 B leads among ties (passes)',mode,ties.length,reversed.length)
}

// Figure 2b: reconstruct the overlay and compare both protocols on a common set.
const overlay=read('order-overlay.csv')
const seriesKey=x=>[x.model,x.engine,x.mode,x.s].join('/')
const at=new Map(overlay.map(x=>[seriesKey(x),x]))
assert.equal(at.size,464)
assert.equal(at.size,overlay.length)
const comparisons=new Map()
for(const [k,a] of group(local,seriesKey)){
  const r=at.get(k)
  assert(r && a.length===8)
  for(const o of ['AB','BA']){
    const b=a.filter(x=>x.order===o)
    const c=sum(b,x=>x.n_C), n=sum(b,x=>x.valid)
    assert.equal(b.length,4)
    assert.deepEqual([c,n,c/n],[+r[o+'_C'],+r[o+'_valid'],+r[o+'_rate']])
  }
  assert(Math.abs((r.BA_rate-r.AB_rate)*100-r.delta_pp)<1e-6)
  let stable=0,cd=0,dc=0
  for(const [layout,p] of group(a,x=>x.condition)){
    const [x,y]=['AB','BA'].map(o=>p.find(t=>t.order===o))
    const key=[r.model,r.engine,r.s,layout,['goal','instant'].includes(r.mode)].join('/')
    if(!comparisons.has(key))comparisons.set(key,{})
    if(![x,y].every(t=>+t.valid===5&&[0,5].includes(+t.n_C)))continue
    stable++
    if(+x.n_C > +y.n_C)cd++
    if(+x.n_C < +y.n_C)dc++
    comparisons.get(key)[r.mode.startsWith('instant')?'immediate':'deliberative']=Number(+x.n_C!==+y.n_C)
  }
  assert.deepEqual([stable,cd,dc,cd+dc],[+r.stable,+r.C_to_D,+r.D_to_C,+r.flips])
}
const matched=[...comparisons.values()]
assert.equal(matched.length,928)
const both=matched.filter(t=>Object.keys(t).length===2)
for(const protocol of ['immediate','deliberative']){
  const eligible=matched.filter(t=>protocol in t)
  const results=[sum(eligible,t=>t[protocol]),eligible.length,sum(both,t=>t[protocol]),both.length]
  assert.deepEqual(results,protocol==='immediate'?[301,926,295,912]:[7,914,7,912])
  console.log('Figure 2b: flips, eligible, common flips, common eligible',protocol,...results)
}
const example=overlay.filter(r=>r.model==='20'&&r.engine==='vllm'&&r.mode==='instant_no_goal')
const sameRate=example.filter(r=>+r.AB_rate===+r.BA_rate)
assert.deepEqual([sameRate.length,sum(sameRate,r=>r.flips),sum(example,r=>r.flips)],[23,46,52])
assert(sameRate.every(r=>+r.C_to_D===1&&+r.D_to_C===1))
assert(overlay.filter(r=>r.model==='120'&&r.engine==='vllm'&&r.mode==='instant')
  .every(r=>+r.AB_rate===0.5&&+r.BA_rate===0.75&&+r.flips===1))
