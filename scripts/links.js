const menu=document.querySelector('details')
let timer
document.addEventListener('click', async event=>{
  if(!event.target.closest('summary'))menu.open=false
  const link=event.target.closest('.copy')
  if(!link)return
  const status=document.querySelector('#feedback')
  clearTimeout(timer)
  try{
    if(location.protocol==='file:')throw Error('local')
    await navigator.clipboard.writeText(link.href)
    status.textContent='Link copied'
  }catch{
    status.textContent='Copy the address from the address bar'
  }
  timer=setTimeout(()=>status.textContent='',3000)
})
