import { useEffect, useState } from 'react'
import {createRoot} from 'react-dom/client'
import Website from './website'
import './site.theme.css'
import './growth.css'

const phone=window.matchMedia('(max-width:699px)')
const routes=['map','model','archive','scores','share','digest']
function current(){
 const index=routes.indexOf(location.hash.slice(1))
 return index<0?(phone.matches?5:0):index
}
function App(){
 const [page,set]=useState(current)
 const [mobile,resize]=useState(phone.matches)
 const [viewer,preview]=useState(false)
 useEffect(()=>{
  const change=()=>{preview(false);set(current())}
  const size=()=>{resize(phone.matches);change()}
  window.addEventListener('hashchange',change)
  phone.addEventListener('change',size)
  return ()=>{window.removeEventListener('hashchange',change);phone.removeEventListener('change',size)}
 },[])
 useEffect(()=>{if(!mobile||viewer)window.scrollTo(0,0)},[page,viewer,mobile])
 return <>
 {viewer&&<button className="backFromX" onClick={()=>preview(false)}>← 返回图卡编辑</button>}
 <Website page={page} mobile={mobile} viewer={viewer} setPage={i=>{location.hash=routes[i];set(i)}} openX={()=>preview(true)}/>
 </>
}
createRoot(document.getElementById('root')!).render(<App/>)
