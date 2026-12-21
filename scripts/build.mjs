import fs from 'node:fs'
import assert from 'node:assert/strict'
import {marked} from 'marked'
const base=new URL('../',import.meta.url)
const read=f=>fs.readFileSync(new URL(f,base),'utf8')
const md=read('paper-en.md')
const ids=new Set()
const titles=[]
const title=md.split('\n')[0].slice(2)
const escape=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
let content=marked.parse(md).replace(/<a id="([a-z0-9-]+)" name="\1"><\/a>\s*(?:<\/p>\s*)?(?=<(?:h[23]|p|table)>)/g,(_,id,offset,html)=>{
 assert(!ids.has(id),id)
 ids.add(id)
 const next=html.slice(offset+_.length).match(/^<h2>([^<]+)<\/h2>/)
 if(next)titles.push('<a href="#'+id+'">'+next[1]+'</a>')
 return '<span class="target" id="'+id+'"><a class="copy" href="#'+id+'" aria-label="Copy link to '+id+'" title="Copy link">#</a></span>'
}).replaceAll('<p><span class="target"','<span class="target"')
.replaceAll('<table>','<div tabindex="0" class="wide"><table>').replaceAll('</table>','</table></div>')
.replace(/<p><img src="([^"]+)" alt="([^"]*)"><\/p>\s*<p><em>(.*?)<\/em><\/p>/g,(_,f,alt,caption)=>{
 const im=fs.readFileSync(new URL(f,base))
 return '<figure><a href="'+f+'"><img width="'+im.readUInt32BE(16)+'" height="'+im.readUInt32BE(20)+'" src="'+f+'" alt="'+alt+'"></a><figcaption>'+caption+'</figcaption></figure>'
})
assert.equal(ids.size,76)
assert.equal(titles.length,15)
assert.equal(content.match(/<figure>/g).length,8)
assert.equal(content.match(/<table>/g).length,14)
assert(!content.includes('<a id='))
for(const id of ids)assert(read('LINKS.md').includes('https://dueyama.github.io/llm-rational-players/#'+id+')'))
const html='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer"><title>'+escape(title)+'</title><style>'+read('scripts/report.css')+'</style></head><body id="top"><header><a href="#top">Strategic choice &nbsp; / &nbsp; Research report</a><details><summary>Contents</summary><nav>'+titles.join('')+'</nav></details></header><main>'+content+'<footer><a href="records/README.md">Data guide</a> · <a href="LICENSE">MIT license</a> · <a href="#top">Back to top</a></footer></main><div role="status" id="feedback"></div><script>'+read('scripts/links.js')+'</script></body></html>'
fs.writeFileSync(new URL('index.html',base),html)
console.log('Built',ids.size,'anchors and',titles.length,'navigation entries.')
