import React,{useState} from 'react'

export async function api(path,body){
  const response=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const data=await response.json()
  if(!response.ok){
    const detail=data.detail??data.errors
    throw new Error(Array.isArray(detail)?detail.map(e=>e.msg??e.message).join('；'):detail??'请求失败')
  }
  return data
}
export function useTask(){
  const [busy,setBusy]=useState(false),[error,setError]=useState('')
  async function run(fn){
    setBusy(true);setError('')
    try{await fn()}catch(e){setError(e.message)}finally{setBusy(false)}
  }
  return {busy,error,run}
}
export function Feedback({task}){
  return <div role="status">{task.busy&&'正在处理…'}{task.error&&<p className="error">{task.error}</p>}</div>
}
export function Location({source:s={}}){
  const labels={source_file:'文件',page_1_based:'解析页',block_1_based:'解析块',parsed_row_1_based:'解析表行',section:'章节',table_1_based:'表',row_1_based:'行',paragraph_1_based:'段落',doc_key:'记录号',record_key:'记录键',source_refs:'图谱引用',sentence_id:'句子',edge_ids:'关系编号',doc_keys:'记录号'}
  return <dl>{s.source_kind==='mineru_unverified'&&<><dt>核对状态</dt><dd>MinerU 解析片段，尚未与 Word 原文核对</dd></>}{Object.entries(labels).filter(([k])=>s[k]!=null).map(([k,l])=><React.Fragment key={k}><dt>{l}</dt><dd>{[].concat(s[k]).join('、')}</dd></React.Fragment>)}</dl>
}
export function Heading({title,children}){return <header className="heading"><h1>{title}</h1>{children}</header>}
