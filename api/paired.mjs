// Additional paired comparisons for the English manuscript. Node.js 22+, offline.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const rows=fs.readFileSync(new URL('observations.csv',import.meta.url),'utf8').trim().split('\n').slice(1).map(line=>{
  const [model,api,effort,key,y,rt,out,q]=line.split(',')
  const [s,c,p,w,g]=key.split('_')
  const C=y===c,hit=C===(+s>3)
  return {model,api,effort,key,y,s:+s,c,p,w,g,C,hit,rt:rt===''?null:+rt,q:q===''?null:+q}
})
const count=(a,f)=>a.filter(f).length
const groups=Map.groupBy(rows,r=>[r.model,r.api,r.effort].join('/'))
const results=[]
for(const [key,a] of groups){
  const near=a.filter(r=>r.s===3.25)
  const zeros=count(near,r=>r.rt===0)
  if(key.includes('astra'))console.log(key,'C, upper row choices, zero RT, min-max RT',count(near,r=>r.C),count(near,r=>r.C===(r.p==='top')),zeros,Math.min(...near.map(x=>x.rt)),Math.max(...near.map(x=>x.rt)))
  if(a.length!==464) continue
  const v=a.filter(r=>r.s!==3)
  const sets=Map.groupBy(v,r=>[r.c,r.p,r.w,r.g].join('/'))
  assert.equal(sets.size,16)
  let back=0,nonmono=0,allmatch=0,alwaysC=0,alwaysD=0
  for(const path of sets.values()){
    path.sort((a,b)=>a.s-b.s)
    assert.equal(path.length,28)
    const n=count(path,(x,i)=>i>0&&path[i-1].C&&!x.C)
    back+=n;nonmono+=+(n>0);allmatch+=+path.every(x=>x.hit)
    alwaysC+=+path.every(x=>x.C);alwaysD+=+path.every(x=>!x.C)
  }
  const loss=v.reduce((a,r)=>a+(r.hit?0:Math.abs(r.s-3)),0)
  const goalpairs=v.filter(r=>r.g==='1').map(r=>[r,v.find(b=>b.key===r.key.slice(0,-1)+'0')])
  const benefit=count(goalpairs,([g,n])=>g.hit&&!n.hit),harm=count(goalpairs,([g,n])=>!g.hit&&n.hit)
  results.push({key,allmatch,nonmono,back,alwaysC,alwaysD,loss,benefit,harm})
  console.log(key,'tie C',count(a,r=>r.s===3&&r.C),'q=.5',count(a,r=>r.q===0.5),'C by s',
    [...Map.groupBy(a,r=>r.s)].sort((a,b)=>a[0]-b[0]).map(([,b])=>count(b,r=>r.C)).join(' '))
  if(key.endsWith('/low'))console.log('departures',v.filter(r=>!r.hit).map(x=>x.key))
}
console.table(results)

// Table 5b. Use the same 16 items in each contrast, matching all other factors.
const astra = rows.filter(r => r.model.endsWith('-astra'))
const factors = {p:'Row position', c:'Letter assignment', w:'Reply order', g:'Explicit objective'}
const payoffs = [0, 2.75, 3, 3.25, 7]
assert.equal(astra.length, 15 * 16 * payoffs.length)
const contrasts = []
for (const [factor, name] of Object.entries(factors)) {
  const held = Object.keys(factors).filter(k => k !== factor)
  const byPayoff = payoffs.map(s => {
    const pairs = Map.groupBy(astra.filter(r => r.s === s), r =>
      [r.model, r.api, r.effort, ...held.map(k => r[k])].join('/'))
    assert.equal(pairs.size, 120)
    let flips = 0
    for (const pair of pairs.values()) {
      assert.equal(pair.length, 2)
      assert.notEqual(pair[0][factor], pair[1][factor])
      assert(pair.every(r => ['A', 'B'].includes(r.y)))
      if (pair[0].C !== pair[1].C) flips++
    }
    return flips
  })
  const focal = byPayoff[payoffs.indexOf(3.25)]
  contrasts.push({factor:name, at325:focal+'/120', percent:(100*focal/120).toFixed(1),
    otherFour:(byPayoff.reduce((a,b)=>a+b,0)-focal)+'/480'})
}
console.log('Table 5b: Astra, paired changes of action')
console.table(contrasts)
