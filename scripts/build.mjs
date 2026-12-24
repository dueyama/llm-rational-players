import fs from 'node:fs'
import assert from 'node:assert/strict'
import {marked} from 'marked'
const base=new URL('../',import.meta.url)
const read=f=>fs.readFileSync(new URL(f,base),'utf8')
const origin='https://dueyama.github.io/llm-rational-players/'
const repo='https://github.com/dueyama/llm-rational-players'
const links=read('LINKS.md')
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const reports=[
  {dir:'',label:'Strategic choice',guide:'records/README.md',counts:[80,16,8,15]},
  {dir:'reproducibility/',label:'vLLM reproducibility',guide:repo+'/tree/main/reproducibility',
   counts:[35,11,7,13]}
]

function render({dir,label,guide,counts}){
  const md=read(dir+'paper-en.md')
  const ids=new Set(), titles=[]
  const title=md.split('\n')[0].slice(2)
  let content=marked.parse(md)
    .replace(/<a id="([a-z0-9-]+)"(?: name="\1")?><\/a>\s*(?:<\/p>\s*)?(?=<(?:h[23]|p|table)>)/g,(match,id,offset,html)=>{
      assert(!ids.has(id),id)
      ids.add(id)
      const next=html.slice(offset+match.length).match(/^<h2>([^<]+)<\/h2>/)
      if(next)titles.push('<a href="#'+id+'">'+next[1]+'</a>')
      return '<span class="target" id="'+id+'"><a class="copy" href="#'+id+'" aria-label="Copy link to '+id+'" title="Copy link">#</a></span>'
    })
    .replaceAll('<p><span class="target"','<span class="target"')
    .replaceAll('<table>','<div tabindex="0" class="wide"><table>').replaceAll('</table>','</table></div>')
    .replace(/<p><img src="([^"]+)" alt="([^"]*)"><\/p>\s*<p><em>(.*?)<\/em><\/p>/g,(_,f,alt,caption)=>{
      const im=fs.readFileSync(new URL(dir+f,base))
      return '<figure><a href="'+f+'"><img width="'+im.readUInt32BE(16)+'" height="'+im.readUInt32BE(20)+'" src="'+f+'" alt="'+alt+'"></a><figcaption>'+caption+'</figcaption></figure>'
    })
  if(dir){
    // The Pages site serves the paper; GitHub renders its guide and source code.
    content=content.replace(/href="(README\.md|verify\.py|figures\.py)"/g,
      (_,f)=>'href="'+repo+'/blob/main/'+dir+f+'"')
  }
  assert.deepEqual([ids.size,titles.length,content.match(/<figure>/g).length,content.match(/<table>/g).length],counts)
  assert(!content.includes('<a id='))
  for(const id of ids)assert(links.includes(origin+dir+'#'+id+')'),dir+id)
  const other=dir ? '<a href="../#trace-split">Original game study</a>' :
    '<a href="reproducibility/">vLLM reproducibility study</a>'
  const html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer"><title>'+escape(title)+'</title><style>'+read('scripts/report.css')+'</style></head><body id="top"><header><a href="#top">'+label+' &nbsp; / &nbsp; Research report</a><details><summary>Contents</summary><nav>'+titles.join('')+'</nav></details></header><main>'+content+'<footer>'+other+' · <a href="'+guide+'">Data guide</a> · <a href="'+(dir?'../':'')+'LICENSE">MIT license</a> · <a href="#top">Back to top</a></footer></main><div role="status" id="feedback"></div><script>'+read('scripts/links.js')+'</script></body></html>'
  return {dir,html,ids}
}

// Check both directions before writing either page.
const pages=reports.map(render)
for(const {dir,html} of pages){
  for(const [,href] of html.matchAll(/href="([^"]+)"/g)){
    const u=new URL(href,origin+dir)
    const target=pages.find(p=>u.href.split('#')[0]===origin+p.dir)
    if(target && u.hash)assert(u.hash==='#top' || target.ids.has(u.hash.slice(1)),href)
  }
}
for(const {dir,html,ids} of pages){
  fs.writeFileSync(new URL(dir+'index.html',base),html)
  console.log('Built',dir+'index.html',ids.size,'anchors.')
}
