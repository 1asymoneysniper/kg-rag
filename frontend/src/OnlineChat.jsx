import React, {useEffect, useRef, useState} from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {api, Heading, Location} from './shared'
const GraphViewer = React.lazy(() => import('./session_kg/GraphViewer'))
import './online-chat.css'

const admin = /^\/webui(?:\/|$)/.test(location.pathname)
import Library, {Upload} from './Library'

try {
  for (const key of ['hydrosafe-admin-chat-v1','hydrosafe-online-chat-v2','hydrosafe-default-query-mode']) {
    localStorage.removeItem(key)
  }
} catch { /* Browser storage may be disabled. */ }

const channel = admin ? 'debug' : 'workspace'
const stages = {
  route:'已识别任务', entity_linking_tool:'正在匹配实体', kg_search_tool:'正在检索关系',
  rag_search_tool:'正在检索原文', extraction_tool:'正在抽取实体与关系',
  evidence_lookup_tool:'正在回查历史证据', condition_check_tool:'正在核对工况',
  synthesizing:'正在综合回答', checking_answer:'正在核对引用',
}
const intents = {knowledge_qa:'知识问答',search:'原文检索',trace:'证据回查',extract:'信息抽取',clarify:'请求澄清'}
async function streamAnswer(sessionId, data, onEvent) {
  const response = await fetch(`/api/online/${sessionId}/ask/stream`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data),
  })
  if (!response.ok) {
    const error = await response.json()
    throw new Error(typeof error.detail === 'string' ? error.detail : '问答请求失败。')
  }
  if (!response.body || !response.headers.get('Content-Type')?.includes('application/x-ndjson')) {
    throw new Error('知识问答未返回进度流。')
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  try {
    while (true) {
      const {value, done} = await reader.read()
      if (done) break
      buffer += value
      const lines = buffer.split('\n')
      buffer = lines.pop()
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.type === 'progress' || event.type === 'answer_text') onEvent(event)
        if (event.type === 'error') throw new Error(event.message)
        if (event.type === 'answer') return event
      }
    }
    throw new Error('连接中断，未收到完整回答。')
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

function Debug({turn}) {
  return <details className="debug" open>
    <summary>{intents[turn.plan.intent]} · {turn.plan.method}识别 · {turn.tools.length} 次调用</summary>
    <p>检索问题　{turn.query}</p>
    <p>图谱关系 {turn.retrieval.graph} 条 · 原文片段 {turn.retrieval.documents} 条</p>
    <details><summary>任务参数</summary><pre>{JSON.stringify(turn.plan,null,2)}</pre></details>
    {turn.tools.map((event,i)=><details key={i}>
      <summary>{event.name} · {event.status==='ok'?'完成':'失败'} · {event.count} 项 · {event.ms} ms</summary>
      <pre>{JSON.stringify(event,null,2)}</pre>
    </details>)}
    {turn.status && <p>回答校验　{turn.status}</p>}
  </details>
}

function Conversation({kb,docs,reload,processing}) {
  const [chats,setChats] = useState([])
  const [id,setId] = useState(null)
  const [scope,setScope] = useState(null)
  const [turns,setTurns] = useState([])
  const [question,setQuestion] = useState('')
  const [busy,setBusy] = useState(false)
  const [stage,setStage] = useState('')
  const [error,setError] = useState('')
  const transcript = useRef(null)
  const path = 'online/'+kb+'/chats'
  const selected = scope ?? docs.map(d=>d.id)
  const localCount = docs.filter(d=>!d.shared && selected.includes(d.id)).length

  async function refresh() {
    setChats(await api(path+'?channel='+channel))
  }
  useEffect(()=>{refresh().catch(e=>setError(e.message))},[kb])
  useEffect(()=>{
    const box = transcript.current
    if (box) box.scrollTop = box.scrollHeight
  },[turns,stage])

  function reset(next=null) {
    setId(null)
    setScope(next)
    setTurns([])
    setQuestion('')
    setError('')
  }

  async function open(chat) {
    setBusy(true)
    try {
      const data = await api(path+'/'+chat.id)
      reset(chat.document_ids)
      setId(chat.id)
      setTurns(data)
    } catch (e) {setError(e.message)}
    finally {setBusy(false)}
  }

  async function remove(chat) {
    if (!window.confirm('删除该对话及其记忆？')) return
    setBusy(true)
    try {
      const response = await fetch('/api/'+path+'/'+chat.id,{method:'DELETE'})
      if (!response.ok) throw new Error('删除失败，请刷新后重试。')
      if (chat.id===id) reset()
      await refresh()
    } catch (e) {setError(e.message)}
    finally {setBusy(false)}
  }

  async function send(event) {
    event.preventDefault()
    if (busy || !question.trim()) return
    const sid = id || crypto.randomUUID()
    setId(sid)
    setScope(selected)
    setBusy(true)
    setError('')
    setStage('正在理解问题…')
    try {
      const result = await streamAnswer(sid,{
        question:question.trim(),knowledge_base_id:kb,document_ids:selected,channel
      },e=>{if(e.type==='progress') setStage(stages[e.stage] || e.stage)})
      setTurns(old=>[...old,result])
      setQuestion('')
      await refresh()
    } catch (e) {setError(e.message)}
    finally {setBusy(false);setStage('')}
  }

  return <>
    <Heading title={admin?'检索调试':'知识问答'}><button disabled={busy} onClick={()=>reset()}>＋ 新建对话</button></Heading>
    <div className="online-layout">
      <section className="panel online-workspace">
        <div className="online-upload">
          <details className="scope">
            <summary>文档范围 · {selected.length} 份{localCount>0 && `（含 ${localCount} 份本地文档）`}</summary>
            <small>更改范围将开始新对话</small>
            {docs.some(d=>d.shared) && docs.some(d=>!d.shared) && <div>
              <button disabled={busy} onClick={()=>reset()}>全部可用</button>
              <button disabled={busy} onClick={()=>reset(docs.filter(d=>d.shared).map(d=>d.id))}>仅企业共享</button>
            </div>}
            {docs.map(d=><label key={d.id}><input type="checkbox" disabled={busy} checked={selected.includes(d.id)}
              onChange={e=>reset(e.target.checked?[...selected,d.id]:selected.filter(x=>x!==d.id))}/>{d.name} v{d.version} · {d.shared?'企业共享':'仅本地'}</label>)}
          </details>
          {!admin && <Upload kb={kb} onChange={reload}/>}
        </div>
        {processing>0 && <p role="status">正在处理 {processing} 份文档，完成后即可在文档范围中选择。</p>}
        {scope && docs.some(d=>!scope.includes(d.id)) && <small>当前对话仅检索已选文档，可在文档范围中添加其他文档并开始新对话。</small>}
        {!docs.length && !processing && <p className="online-empty">暂无可用文档。可直接输入“提取实体和关系：”并附上原文。</p>}
        <div className="online-messages" ref={transcript} aria-label="对话记录">
          {turns.map(turn=><article className="online-turn" key={turn.id}>
            <div className="online-bubble online-bubble-user">{turn.text}</div>
            <div className="online-bubble online-bubble-agent">
              <div className="online-answer"><ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml disallowedElements={['img','a']} unwrapDisallowed>{turn.answer}</ReactMarkdown></div>
              {turn.retrieval.errors.length>0 && <p className="error">{turn.retrieval.errors.join('、')}检索失败</p>}
              {turn.evidence.map(e=><details key={e.citation} className="citation">
                <summary>[{e.citation}] {e.channel==='graph'?'图谱':'原文'} · {e.source_file}</summary>
                <Location source={e}/><blockquote>{e.excerpt}</blockquote>
              </details>)}
              {admin && <Debug turn={turn}/>}
            </div>
          </article>)}
          {stage && <p role="status">{stage}</p>}
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <form className="online-composer" onSubmit={send}>
          <textarea aria-label="你的问题" placeholder="提问、查找原文，或提取文本中的实体和关系" disabled={busy} maxLength={4096} value={question} onChange={e=>setQuestion(e.target.value)}/>
          <button className="primary" disabled={busy||!question.trim()}>发送问题 →</button>
        </form>
      </section>
      <aside className="panel"><h2>历史对话</h2>
        <ul className="online-history">{chats.map(chat=><li key={chat.id}>
          <button disabled={busy} aria-current={chat.id===id?'true':undefined} onClick={()=>open(chat)}>
            <strong>{chat.title}</strong><small>{new Date(chat.updated*1000).toLocaleString()}</small>
          </button>
          <button disabled={busy} aria-label={'删除对话 '+chat.title} onClick={()=>remove(chat)}>删除</button>
        </li>)}</ul>
      </aside>
    </div>
  </>
}

function Workspace({kb,review}) {
  const [tab,setTab] = useState(review||admin?'documents':'chat')
  const [docs,setDocs] = useState([])
  const [view,setView] = useState('cards')
  const [doc,setDoc] = useState('')
  const [error,setError] = useState('')
  const [revision,setRevision] = useState(0)
  const reload = ()=>setRevision(v=>v+1)
  useEffect(()=>{
    let active=true
    let timer
    async function poll() {
      try {
        const rows = await api('online/'+kb+'/documents')
        if (active) {setDocs(rows);setError('')}
      } catch(e) {if(active)setError(e.message)}
      if(active) timer=setTimeout(poll,3000)
    }
    poll()
    return ()=>{active=false;clearTimeout(timer)}
  },[kb,revision])
  const ready = docs.filter(d=>d.available)
  const processing = docs.filter(d=>!['ready','error'].includes(d.stage)).length
  return <>
    {admin && !review && <nav className="admin-nav" aria-label="管理功能">
      {Object.entries({documents:'文档管理',graphs:'知识图谱',chat:'检索调试'}).map(([key,label])=>
        <button key={key} aria-pressed={key===tab} onClick={()=>setTab(key)}>{label}</button>)}
    </nav>}
    {error && <p className="error">{error}</p>}
    <React.Suspense fallback={<p>正在加载图谱…</p>}>
      {tab==='documents' && <Library kb={kb} docs={docs} review={review} viewer={GraphViewer} onChange={reload}/>}
      {tab==='graphs' && <>
        <div className="graph-header-controls">
          {Object.entries({cards:'关系卡片',layers:'关系分层',clusters:'连通分组'}).map(([key,label])=>
            <button key={key} aria-pressed={key===view} onClick={()=>setView(key)}>{label}</button>)}
          <label className="graph-select">选择文档<select value={doc} onChange={e=>setDoc(e.target.value)}>
            <option value="">请选择文档</option>
            {ready.map(d=><option key={d.id} value={d.id}>{d.name} v{d.version} · {d.shared?'企业共享':'仅本地'}</option>)}
          </select></label>
          {doc && <a href={'/api/online/'+kb+'/graphs/'+doc+'/html?download=true'}>导出图谱</a>}
        </div>
        {doc && <section className="panel"><GraphViewer key={doc} session={kb} batch={doc} selectedView={view}/></section>}
      </>}
    </React.Suspense>
    <div hidden={tab!=='chat'}>{!review && <Conversation kb={kb} docs={ready} processing={processing} reload={reload}/>}</div>
  </>
}

export default function OnlineChat() {
  const [bases,setBases] = useState([])
  const [kb,setKb] = useState('')
  const [review,setReview] = useState(false)
  const [error,setError] = useState('')
  useEffect(()=>{
    Promise.all([api('role'),api('online/bases')]).then(([role,rows])=>{
      setReview(role.review)
      setBases(rows)
      setKb(rows[0].id)
      document.title=role.review?'HydroSafe · 审批后台':'HydroSafe · 知识问答'
    }).catch(e=>setError(e.message))
  },[])
  async function create() {
    const name=window.prompt('新知识库名称')?.trim()
    if(!name) return
    try {
      const row=await api('online/bases',{name})
      setBases(old=>[...old,row])
      setKb(row.id)
      setError('')
    } catch(e) {setError(e.message)}
  }
  return <>
    <header className="entry-bar">
      <div className="entry-brand"><strong>HydroSafe</strong><h1>{review?'入库审批后台':admin?'知识库管理台':'问答空间'}</h1></div>
      <div className="base-select">
        <select aria-label="知识库" value={kb} onChange={e=>setKb(e.target.value)}>
          {bases.map(b=><option value={b.id} key={b.id}>{b.name}</option>)}
        </select>
        {admin && !review && <button onClick={create}>＋ 知识库</button>}
      </div>
      {!review && <a href={admin?'/workspace':'/webui'}>{admin?'进入问答空间':'打开管理台'} ↗</a>}
    </header>
    {error && <p className="error">{error}</p>}
    {kb && <Workspace key={kb} kb={kb} review={review}/>}
  </>
}
