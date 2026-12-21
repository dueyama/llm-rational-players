// Inspect one reconstructed request offline. This script never sends it.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const read=f=>fs.readFileSync(new URL('../'+f,import.meta.url),'utf8')
const json=f=>JSON.parse(read(f))
export function request(group,row){
  if(group==='api'){
    if(row.api!=='Responses')return json('records/choice-prompts.json')[row.api][row.key]
    const {instructions,input}=json('api/prompts.json')[row.key]
    return {model:row.model,reasoning:{effort:row.effort},instructions,input,
      max_output_tokens:1536,store:false,service_tier:'default'}
  }
  const deliberative=group==='deliberative'
  const added=group==='instant-no-goal'||group==='instant-ba'
  const prompt=json(added?'records/'+group+'-prompts.json':'records/local-prompts.json')[row.sha].ids
  const n=deliberative?3840:1
  const base={prompt,seed:+row.seed,temperature:0,top_p:1,min_p:0,
    presence_penalty:0,frequency_penalty:0}
  if(row.engine==='ollama')return {...base,...(deliberative||added?{stream:false}:{}),
    n_predict:n,top_k:0,repeat_penalty:1,n_probs:20,return_tokens:true,
    cache_prompt:false,post_sampling_probs:false}
  return {...base,stream:false,model:'gpt-oss-'+row.model+'b',top_k:-1,
    repetition_penalty:1,max_tokens:n,add_special_tokens:false,logprobs:20,
    return_token_ids:true,...(deliberative?{skip_special_tokens:false,
    stop_token_ids:[200002,200012,199999]}:{})}
}
const [group='immediate',id='1']=process.argv.slice(2)
assert(['immediate','instant-ba','instant-no-goal','deliberative','api'].includes(group))
const rows=read(group==='instant-ba'?'local/data/immediate-ba-fill.csv':group==='instant-no-goal'?'local/data/immediate-no-goal.csv':'records/'+group+'.csv').trim().split(/\r?\n/)
assert(Number.isInteger(+id)&&+id>=1&&+id<rows.length)
const data=rows[+id].split(',')
const row=Object.fromEntries(rows[0].split(',').map((k,i)=>[k,data[i]]))
console.log(JSON.stringify(request(group,row),null,2))
