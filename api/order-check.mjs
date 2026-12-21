// Audit Figures 3b and 4b offline. Each saved observation must enter exactly one pair.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const read = name => readFileSync(new URL(name, import.meta.url), 'utf8')
function csv(name, expected) {
  const [header,...rows] = read(name+'.csv').trim().split(/\r?\n/)
  const fields = header.split(',')
  assert.equal(rows.length, expected)
  return rows.map(row => {
    const values = row.split(',')
    assert.equal(values.length, fields.length)
    return Object.fromEntries(fields.map((k,i)=>[k,values[i]]))
  })
}
const prompts = JSON.parse(read('prompts.json'))
const setting = r => [r.model,r.api,r.effort].join('/')
const observations = new Map(csv('observations',3296).map(r=>[setting(r)+'/'+r.key,r.answer]))
assert.equal(observations.size,3296)
const pairs = csv('order-pairs',1648)
for (const r of pairs) {
  for (const order of ['AB','BA']) {
    const key = [Number(r.s).toFixed(2),r.coop,r.position,order,r.goal].join('_')
    assert.equal(key,r['key_'+order])
    const id = setting(r)+'/'+key
    const answer = observations.get(id)
    assert(['A','B'].includes(answer),id)
    assert.equal(answer,r['answer_'+order])
    assert.equal(+(answer===r.coop),+r[order+'_C'])
    observations.delete(id)
  }
  const a = prompts[r.key_AB]
  assert(a.input.endsWith('single letter A or B.'))
  assert.deepEqual({...a,input:a.input.replace(/A or B\.$/,'B or A.')},prompts[r.key_BA])
  assert.equal(+r.flip,+(r.AB_C!==r.BA_C))
}
assert.equal(observations.size,0)
const common = [0,2.75,3,3.25,7]
const count = (rows,f) => rows.filter(f).length
const flips = rows => count(rows,p=>+p.flip)
const summary = csv('order-summary',78)
const payoff = csv('order-payoff',678)
const seen = new Set()
for (const r of [...summary,...payoff]) {
  const id = [setting(r),r.grid,r.goal,r.s].join('/')
  assert(!seen.has(id),id)
  seen.add(id)
  assert(['5','29'].includes(r.grid) && ['both','1','0'].includes(r.goal))
  const rows = pairs.filter(p => setting(p)===setting(r) &&
    (r.grid==='29' || common.includes(+p.s)) &&
    (r.goal==='both' || r.goal===p.goal) && (r.s===undefined || +p.s===+r.s))
  assert.equal(rows.length,(r.s===undefined?+r.grid:1)*(r.goal==='both'?8:4),id)
  const strict = rows.filter(p=>+p.s!==3)
  const expected = {
    pairs:rows.length,AB_C:count(rows,p=>+p.AB_C),BA_C:count(rows,p=>+p.BA_C),
    C_to_D:count(rows,p=>+p.flip && +p.AB_C),D_to_C:count(rows,p=>+p.flip && +p.BA_C),
    flips:flips(rows),flip_rate:flips(rows)/rows.length,
    outside_tie_flips:flips(strict),outside_tie_pairs:strict.length
  }
  for (const [key,n] of Object.entries(expected)) assert.equal(+r[key],n,id+' '+key)
}
const astra = pairs.filter(p=>p.model.endsWith('-astra'))
for (const [at325,n,k] of [[true,120,19],[false,480,0]]) {
  const subset = astra.filter(p=>(+p.s===3.25)===at325)
  assert.deepEqual([subset.length,flips(subset)],[n,k])
}
const luna = pairs.filter(p=>p.model.endsWith('-luna') && +p.flip)
assert.equal(new Set(luna.filter(p=>p.effort==='none').map(p=>+p.s)).size,26)
assert.deepEqual(luna.filter(p=>p.effort==='low').map(p=>[+p.s,+p.goal]).sort(),[[3.25,1],[4,1],[6.75,1]])
console.log('Checked 3,296 responses, 1,648 pairs, 78 summaries and 678 payoff cells.')
for(const r of summary.filter(p=>p.grid==='29' && p.goal==='both'))
  console.log(setting(r),r.flips+'/'+r.pairs,'flips; C to D:',r.C_to_D,'D to C:',r.D_to_C)
