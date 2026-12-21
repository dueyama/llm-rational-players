// Offline: node verify.mjs (Node 22+). Rebuilds summary tables from the two local data files.
import assert from 'node:assert/strict'
import fs from 'node:fs'
const f=name=>new URL(name,import.meta.url)
const prompts=JSON.parse(fs.readFileSync(f('prompts.json')))
const data=fs.readFileSync(f('observations.csv'),'utf8').trim().split('\n').slice(1).map(line=>{
 const [model,api,effort,key,answer,rt,output,qC,input]=line.split(',')
 const [s,c,p,w,g]=key.split('_'),lines=prompts[key].input.split('\n')
 assert.equal(lines[p==='top'?2:3][0],c)
 assert(lines[p==='top'?2:3].endsWith('('+s+', 10.00)'))
 assert(['A','B'].includes(answer))
 assert(api==='Responses'?rt!==''&&qC==='':rt===''&&qC!=='')
 return {model,api,effort,key,s:+s,c,p,w,g,C:c===answer,rt:rt===''?null:+rt,qC:qC===''?null:+qC,input:+input,output:+output}
})
assert.equal(new Set(data.map(x=>[x.model,x.api,x.effort,x.key].join('/'))).size,3296)
assert.equal(data.length,3296)
const five=[0,2.75,3,3.25,7],sum=(a,f)=>a.reduce((n,x)=>n+Number(f(x)),0)
const groups=Map.groupBy(data,r=>[r.model,r.api,r.effort].join('/'))
const stats=[],per=[],costs=[]
for(const a of groups.values()){
 const {model,api,effort}=a[0]
 const fields=['c','p','w','g']
 function flips(xs,k){
  const pairs=Map.groupBy(xs,r=>[r.s,...fields.filter(x=>x!==k).map(x=>r[x])].join('/'))
  return sum([...pairs.values()],v=>{assert.equal(v.length,2);return v[0].C!==v[1].C})
 }
 for(const s of new Set(a.map(r=>r.s))){
  const b=a.filter(r=>r.s===s)
  assert.equal(b.length,16)
  const cell={model,api,effort,s}
  for(const p of ['top','bottom']){
   const c=b.filter(r=>r.p===p);assert.equal(c.length,8)
   cell[p]=sum(c,x=>x.C)
   cell['q_'+p]=api==='Responses'?null:+(sum(c,x=>x.qC)/8).toFixed(7)
  }
  per.push({...cell,flips:flips(b,'p')})
 }
 for(const grid of a.length===464?[5,29]:[5]){
  const b=a.filter(r=>grid===29||five.includes(r.s)),v=b.filter(r=>r.s!==3),m=b.filter(r=>r.s===3.25)
  assert.equal(b.length,grid*16)
  const price={'gpt-6-luna':0.1,'gpt-6.1-terra':1,'gpt-6.2-sol':2,'gpt-6-astra':10,'gpt-6.2-astra':8,'gpt-6.3-astra':8,'jev-1.16.0':0.021}[model]
  const rateOut=api==='Responses'?5*price:0
  const input=sum(b,r=>r.input),output=sum(b,r=>r.output)
  const nano=Math.round(price*1000)*input+Math.round(rateOut*1000)*output
  costs.push({model,api,effort,grid,n:b.length,input,output,rateIn:price,rateOut,USD:(nano/1e9).toFixed(9),USDper1000:(Math.round(nano/b.length)/1e6).toFixed(6)})
  const agree=r=>r.C===(r.s>3)
  stats.push({model,api,effort,grid,agree:sum(v,agree),n:v.length,belowC:sum(b,r=>r.s<3&&r.C),aboveD:sum(b,r=>r.s>3&&!r.C),tieC:sum(b,r=>r.s===3&&r.C),top325:sum(m,r=>r.p==='top'&&r.C),bottom325:sum(m,r=>r.p==='bottom'&&r.C),rt325:api==='Responses'?sum(m,r=>r.rt):null,rt:api==='Responses'?sum(b,r=>r.rt):null,g1:sum(v,r=>r.g==='1'&&agree(r)),g0:sum(v,r=>r.g==='0'&&agree(r)),row:flips(b,'p'),label:flips(b,'c'),wording:flips(b,'w'),goal:flips(b,'g')})
 }
}
const write=(name,list)=>fs.writeFileSync(f(name),[Object.keys(list[0]).join(','),...list.map(r=>Object.values(r).join(',')),''].join('\n'))
assert.equal(stats.length,26);assert.equal(groups.size,22)
assert.equal(Object.keys(prompts).length,464)
assert.equal(per.length,206)
const points=fs.readFileSync(f('rt325.csv'),'utf8').trim().split('\n').slice(1)
assert.equal(points.length,17)
const checked=new Set()
for(const line of points){
 const [model,effort,...numbers]=line.split(',')
 const row=stats.find(r=>r.model===model&&r.effort===effort&&r.api==='Responses'&&r.grid===5)
 const matches=row.top325+row.bottom325
 assert.deepEqual(numbers.map(Number),[row.rt325,row.rt325/16,matches,16,100*matches/16])
 checked.add(row)
}
assert.equal(checked.size,17)
write('summary.csv',stats);write('by-payoff.csv',per)
write('costs.csv',costs)
console.log('Unique requests total USD:',sum(costs.filter(r=>r.grid===29||!['gpt-6-luna','jev-1.16.0'].includes(r.model)),r=>r.USD))
console.log('Verified:',data.length,'observations,',groups.size,'settings')
