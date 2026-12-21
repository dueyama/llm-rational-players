// Offline alignment of the common AB, explicit-objective design.
import assert from 'node:assert/strict'
import fs from 'node:fs'
const read=name=>fs.readFileSync(new URL(name,import.meta.url),'utf8').trim().split('\n').slice(1).map(s=>s.split(','))
const local=read('local/data/20261221-game-reason-goal-by-layout.csv')
const api=read('api/observations.csv')
const payoffs=['0.00','2.75','3.25','7.00']
const items=payoffs.flatMap(s=>['A','B'].flatMap(c=>['top','bottom'].map(p=>[s,c,p].join('_'))))
const rows=new Map()
function record(name,key,value){
 if(!items.includes(key))return
 if(!rows.has(name)) rows.set(name,new Map())
 const a=rows.get(name)
 assert(!a.has(key))
 a.set(key,value)
}
for(const [model,engine,order,s,cond,mode,C,valid] of local){
 if(order!=='AB'||mode==='no_goal')continue
 assert([0,5].includes(+valid)&&[0,5].includes(+C))
 record([model,engine,mode].join(' '),s+'_'+cond,+valid?(+C?'C':'D'):'-')
}
for(const [model,endpoint,effort,key,answer] of api){
 if(!key.endsWith('_AB_1'))continue
 record([model,endpoint,effort].join(' '),key.slice(0,-5),key.split('_')[1]===answer?'C':'D')
}
assert.equal(rows.size,30)
for(const [name,a] of rows){
 assert.equal(a.size,16)
 const choices=items.map(k=>a.get(k))
 const n=choices.filter(y=>y!=='-').length
 const matches=choices.filter((y,i)=>y===(i<8?'D':'C')).length
 console.log(name,choices.join('').match(/.{4}/g).join(' '),matches+'/'+n)
}
