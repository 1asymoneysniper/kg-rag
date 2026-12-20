import React, {useRef, useState} from 'react'
import {api} from './shared'

const stages = {queued:'排队中', parsing:'解析', extracting:'抽取', cleaning:'清洗', merging:'融合', validating:'校验', indexing:'本地索引', ready:'本地就绪', error:'失败', retry:'重试'}
const reviews = {waiting:'待处理', pending:'待审批', approved:'已通过', rejected:'已驳回', resubmit:'重新提交'}
const phases = Object.keys(stages).slice(1,7)
const date = value => new Date(value*1000).toLocaleString('zh-CN',{hour12:false})

export function Upload({kb,onChange}) {
  const input = useRef(null)
  const dialog = useRef(null)
  const [drag,setDrag] = useState(false)
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  async function upload(files) {
    if (!files.length || busy) return
    setBusy(true)
    setDrag(false)
    setError('')
    const form = new FormData()
    for (const file of files) form.append('files',file)
    try {
      const response = await fetch('/api/online/'+kb+'/uploads/'+crypto.randomUUID(),{method:'POST',body:form})
      if (!response.ok) throw new Error((await response.json()).detail || '上传失败')
      dialog.current?.close()
      onChange()
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }
  return <>
    <button className="primary" onClick={() => {setError(''); dialog.current.showModal()}}>↑ 上传</button>
    <dialog className="upload-dialog" ref={dialog}>
      <div className="upload-dialog-header"><h2>上传文档</h2><button aria-label="关闭" onClick={() => dialog.current.close()}>×</button></div>
      <input ref={input} type="file" multiple hidden accept=".pdf,.doc,.docx,.xls,.xlsx,.md,.txt,.csv,.html,.htm"
        onChange={e => {upload(Array.from(e.target.files)); e.target.value=''}}/>
      <button className={'upload-dropzone'+(drag?' is-dragging':'')} disabled={busy}
        onDragOver={e => {e.preventDefault();setDrag(true)}} onDragLeave={() => setDrag(false)}
        onDrop={e => {e.preventDefault();upload(e.dataTransfer.files)}} onClick={() => input.current.click()}>
        <strong>{busy?'正在上传…':'拖拽文件到这里，或点击选择文件'}</strong>
        <span>支持 PDF、Word、Excel、Markdown、TXT、CSV 或 HTML</span>
      </button>
      <p>本地处理完成后即可问答和查看图谱。审批通过后才会共享至企业知识库。</p>
      {error && <p role="alert" className="error">{error}</p>}
    </dialog>
  </>
}

export default function Library({kb,docs,review,onChange,viewer:Viewer}) {
  const [filter,setFilter] = useState('')
  const [search,setSearch] = useState('')
  const [selected,select] = useState('')
  const [actor,setActor] = useState('')
  const [note,setNote] = useState('')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const row = docs.find(d => d.id === selected)
  const filters = review ? {pending:'待审批',approved:'已通过',rejected:'已驳回'} : {processing:'处理中',ready:'本地就绪',error:'失败'}
  const matches = (d,key) => !key || (review ? d.review === key : key==='processing' ? !['ready','error'].includes(d.stage) : d.stage===key)
  const shown = docs.filter(d => matches(d,filter) && d.name.toLowerCase().includes(search.trim().toLowerCase()))
  async function act(doc,action) {
    setBusy(true)
    setError('')
    try {
      const retry = action==='retry'
      await api('online/'+kb+'/documents/'+doc.id+(retry?'/retry':'/decision'),
        retry ? {} : {action,actor,note,revision:doc.revision})
      setNote('')
    } catch (e) {setError(e.message)}
    finally {setBusy(false);onChange()}
  }
  return <section className="panel library">
    <div className="online-upload"><h2>{review?'文档审批':'知识库文档'}</h2>
      {!review && <Upload kb={kb} onChange={onChange}/>}
    </div>
    <div className="document-list">
      <div className="document-list-header">
        <div className="document-filters">
          {Object.entries({'':'全部',...filters}).map(([key,label]) =>
            <button key={key} aria-pressed={filter===key} onClick={()=>setFilter(key)}>{label} ({docs.filter(d=>matches(d,key)).length})</button>)}
        </div>
        <input type="search" placeholder="查找文件名" value={search} onChange={e=>setSearch(e.target.value)}/>
      </div>
      <div className="document-table-scroll"><table className="document-table">
        <thead><tr>{['ID','文件名','处理进度','共享审批','大小','分块','实体','关系','创建时间','更新时间'].map(h=><th key={h}>{h}</th>)}</tr></thead>
        <tbody>{shown.map(d=><tr key={d.id} aria-selected={selected===d.id}>
          <td title={d.id}>{d.id.slice(0,8)}</td>
          <td><button className="file-name" title={d.name} onClick={()=>{select(d.id);setNote('');setError('')}}>{d.name}</button> v{d.version}</td>
          <td className={'status-'+d.stage}>{stages[d.stage]} {d.stage==='error' && !review && <button disabled={busy} onClick={()=>act(d,'retry')}>重试</button>}</td>
          <td>{d.shared?'已共享':reviews[d.review]}</td><td>{(d.size/1024).toFixed(1)} KB</td>
          <td>{d.chunks}</td><td>{d.entities}</td><td>{d.relations}</td><td>{date(d.created)}</td><td>{date(d.updated)}</td>
        </tr>)}</tbody>
      </table></div>
      {!shown.length && <p className="document-empty">暂无符合条件的文档</p>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    {row && <section className="doc-detail">
      <h3>{row.name} · v{row.version}</h3>
      <ol className="online-stages">{phases.map(key=><li key={key} aria-current={row.stage===key?'step':undefined}>
        {row.events.some(e=>e.action===key && e.attempt===row.attempts)?'✓ ':''}{stages[key]}</li>)}</ol>
      <p>本地图谱 {stages[row.graph] || '等待中'} · 本地向量 {stages[row.vectors] || '等待中'} · {row.shared?'企业共享':'仅本地'} · 审批 {reviews[row.review]} · 正式入库 {row.formal}</p>
      {row.error && <p className="error">{row.error}</p>}
      <details><summary>处理与审批记录 · 第 {row.attempts} 次处理</summary>
        <small>SHA-256 {row.sha256}</small>
        {row.events.map((e,i)=><p key={i}>{date(e.at)} · {e.actor} · {reviews[e.action] || stages[e.action]} {e.note}</p>)}
      </details>
      {review && row.stage==='ready' && <>
        {row.review!=='approved' && <div className="review-form">
          <label>操作人<input maxLength={80} value={actor} onChange={e=>setActor(e.target.value)}/></label>
          <label>审批意见<input maxLength={1000} placeholder="驳回时必填" value={note} onChange={e=>setNote(e.target.value)}/></label>
          {row.review==='pending' ? <>
            <button className="primary" disabled={busy||!actor.trim()} onClick={()=>act(row,'approved')}>通过</button>
            <button disabled={busy||!actor.trim()||!note.trim()} onClick={()=>act(row,'rejected')}>驳回</button>
          </> : <button disabled={busy||!actor.trim()} onClick={()=>act(row,'resubmit')}>重新提交</button>}
        </div>}
        <Viewer review key={row.id} session={kb} batch={row.id} selectedView="cards"/>
      </>}
    </section>}
  </section>
}
