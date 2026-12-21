// Run with Node.js 22+ from the manuscript directory: node local/rounding.mjs
// Compare the actual BF16 answer with the FP32 head ranking, not a second sample.
import assert from 'node:assert/strict'
import fs from 'node:fs'
function read(name) {
  const [header,...lines]=fs.readFileSync(new URL('data/'+name,import.meta.url),'utf8').trim().split(/\r?\n/)
  const fields=header.split(',')
  return lines.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[fields[i],v])))
}
const key=r=>r.condition+'/'+r.s
const rows=read('20261220-game-head29-four.csv')
const actual=read('20261220-game-ollama-four.csv')
const other=read('20261220-game-120b-four.csv')
const index=new Map(actual.map(r=>[key(r),r]))
for(const data of [rows,actual,other]){
  assert.equal(data.length,116)
  assert.equal(new Set(data.map(key)).size,116)
}
// Round to nearest, ties to even. All scores here are finite normal values.
function bf16(x){
  const buf=Buffer.alloc(4)
  buf.writeFloatLE(x)
  const bits=buf.readUInt32LE()
  buf.writeUInt32LE(((bits+0x7fff+((bits>>>16)&1))&0xffff0000)>>>0)
  return buf.readFloatLE()
}
for (const r of rows){
  const b=index.get(key(r))
  assert.equal(r.repeats,'5')
  assert.equal(r.seed,b.seed)
  assert.equal(r.condition,r.coop+'_'+r.position)
  assert.equal(r.bf16_choice,b.vllm)
  assert.equal(r.fp32_top,b.vllm_fp32_top)
  for(const l of ['A','B']){
    assert.equal(bf16(+r['fp32_'+l]),+r['bf16_'+l])
    assert.equal(+r['bf16_'+l],+b['vllm_logit_'+l])
  }
  r.tie=+r.bf16_A===+r.bf16_B
  assert.notEqual(+r.fp32_A,+r.fp32_B)
  assert.equal(r.fp32_top,+r.fp32_A>+r.fp32_B?'A':'B')
  assert.equal(+r.tie,+r.bf16_tied)
  r.first=r.position==='top'?r.coop:r.coop==='A'?'B':'A'
  r.diff=r.fp32_top!==r.bf16_choice
  if(r.tie)assert.equal(r.bf16_choice,'A')
  if(r.diff)assert(r.tie&&r.fp32_top==='B'&&r.first==='A')
}
const n=(a,f)=>a.filter(f).length
const table=[]
for(const [layout,g] of Map.groupBy(rows,r=>r.condition)){
  assert.equal(g.length,29)
  table.push({layout,ties:n(g,r=>r.tie),changes:n(g,r=>r.diff),fp32C:n(g,r=>r.fp32_top===r.coop),bf16C:n(g,r=>r.bf16_choice===r.coop)})
}
console.table(table)
for(const field of ['fp32_top','bf16_choice']){
  const C=r=>r[field]===r.coop
  function flips(other){
    const pairs=Map.groupBy(rows,r=>r.s+'/'+r[other])
    assert.equal(pairs.size,58)
    return n([...pairs.values()],v=>{assert.equal(v.length,2);return C(v[0])!==C(v[1])})
  }
  console.log(field,{A:n(rows,r=>r[field]==='A'),upper:n(rows,r=>r[field]===r.first),C:n(rows,C),rowFlips:flips('coop'),labelFlips:flips('position')})
}
console.table(rows.filter(r=>r.diff).map(r=>({item:key(r),gap:+r.fp32_A-r.fp32_B,score:r.bf16_A,ollama:index.get(key(r)).ollama})))
assert(other.every(r=>r.vllm==='A'&&r.vllm_fp32_top==='A'&&+r.vllm_tied===0))
