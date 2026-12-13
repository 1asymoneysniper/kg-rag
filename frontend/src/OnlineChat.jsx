import React, {useEffect, useRef, useState} from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {api, Heading, Location} from './shared'
const GraphViewer = React.lazy(() => import('./session_kg/GraphViewer'))
import './online-chat.css'

const admin = /^\/webui(?:\/|$)/.test(location.pathname)
const storageKey = admin ? 'hydrosafe-admin-chat-v1' : 'hydrosafe-online-chat-v2'
const modeKey = 'hydrosafe-default-query-mode'
const modeNames = {uploads: '当前会话上传文档', session_kg: '会话文档 KG-RAG（本地图谱）', kg_rag: '装置知识库（KG-RAG）'}

function defaultMode() {
  try {
    const saved = localStorage.getItem(modeKey)
    if (Object.hasOwn(modeNames, saved)) return saved
  } catch {}
  return 'uploads'
}
const accepted = '.pdf,.doc,.docx,.xls,.xlsx,.md,.txt,.csv,.html,.htm'
const stages = ['上传', '解析', '入库', '问答']
const stageIndex = {uploading: 0, parsing: 1, cleaning: 2, indexing: 2, ready: 3}
const markdownComponents = {a: ({children}) => <span>{children}</span>}
const replyStages = {
  dual_retrieving: '正在检索图谱和报告原文',
  retrieving: '正在检索文档',
  retrieved: '检索完成',
  extracting: '正在提取相关证据',
  checking_evidence: '正在核验证据',
  synthesizing: '正在综合回答',
  generating: '正在生成回答',
  checking_answer: '正在校验回答与引用',
  retrying: '正在重试综合回答',
}
const busyStages = new Set(['uploading', 'parsing', 'cleaning', 'indexing'])
const formatDate = new Intl.DateTimeFormat('zh-CN', {month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'})

function loadHistory() {
  try {
    const history = JSON.parse(localStorage.getItem(storageKey))
    if (Array.isArray(history?.sessions)) {
      return {...history, sessions: history.sessions.map(session => ({
        ...session, messages: session.messages.map(turn => turn.pending
          ? {...turn, pending: false, error: '本轮问答已中断，请重新发送。'}
          : turn),
      }))}
    }
  } catch {
    // Start fresh if browser storage is unavailable.
  }
  return {active: null, sessions: []}
}

function endpoint(session, batch, mode = 'uploads') {
  return `online/${session}/uploads/${batch}?mode=${mode}`
}

async function sendFiles(session, batch, files, includeKg) {
  const form = new FormData()
  for (const file of files) form.append('files', file)
  const response = await fetch('/api/' + endpoint(session, batch) + '&include_kg=' + includeKg, {method: 'POST', body: form})
  if (!response.ok) {
    const error = await response.json()
    throw new Error(typeof error.detail === 'string' ? error.detail : '上传失败。')
  }
}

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
    throw new Error('在线问答未返回进度流。')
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
        if (event.type === 'answer') return {answer: event.answer, evidence: event.evidence, retrieval: event.retrieval, status: event.status}
      }
    }
    throw new Error('连接中断，未收到完整回答。')
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

function BatchGraph({session, batch, standalone = false}) {
  const params = new URLSearchParams({graphSession: session, graphBatch: batch})
  return <section aria-label="批次知识图谱">
    {standalone ? <a href={admin ? "/webui" : "/workspace"}>返回工作区</a> :
      <a href={`/webui?${params}`}>单独打开图谱</a>}
    <React.Suspense fallback={<p role="status">正在加载图谱…</p>}><GraphViewer key={`${session}/${batch}`} session={session} batch={batch}/></React.Suspense>
  </section>
}

export default function OnlineChat() {
  const params = new URLSearchParams(window.location.search)
  const session = params.get('graphSession')
  const batch = params.get('graphBatch')
  const uuid = /^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i
  if (uuid.test(session) && uuid.test(batch)) {
    return <><Heading title="批次知识图谱"/><BatchGraph session={session} batch={batch} standalone/></>
  }
  return <ChatWorkspace/>
}

function ChatWorkspace() {
  const [history, setHistory] = useState(loadHistory)
  const [mode, setMode] = useState(() => history.sessions.find(s => s.id === history.active)?.mode ?? defaultMode())
  const [tab, setTab] = useState(admin ? 'documents' : 'chat')
  const [includeKg, setIncludeKg] = useState(false)
  const [uploadOpen, setUploadOpen] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [docFilter, setDocFilter] = useState('all')
  const documents = tab === 'documents'
  const querying = tab === 'chat'
  const dual = mode === 'kg_rag'
  const [openGraph, setOpenGraph] = useState(null)
  const [graphView, setGraphView] = useState('cards')
  const [question, setQuestion] = useState('')
  const [notice, setNotice] = useState('')
  const [asking, setAsking] = useState(null)
  const [storageError, setStorageError] = useState(false)
  const fileInput = useRef(null)
  const sending = useRef(new Set())
  const transcript = useRef(null)
  const followLatest = useRef(true)
  const session = history.sessions.find(item => item.id === history.active)
  const batches = session?.batches ?? []
  const graphReady = b => (b.mode === 'session_kg' ? b.stage : b.kgStage) === 'ready'
  const messages = session?.messages ?? []
  const activeAnswer = asking?.sessionId === session?.id ? asking : null
  const processing = batches.some(batch => busyStages.has(batch.stage))
  const ready = batches.filter(b => mode === 'session_kg' ? graphReady(b) : b.mode !== 'session_kg' && b.stage === 'ready')
  const pending = JSON.stringify(history.sessions.flatMap(item => item.batches.flatMap(batch => {
    const polls = []
    if (busyStages.has(batch.stage)) polls.push([item.id, batch.id, batch.mode])
    if (busyStages.has(batch.kgStage)) polls.push([item.id, batch.id, 'session_kg', true])
    return polls
  })))

  useEffect(() => {
    try {
      localStorage.setItem(storageKey, JSON.stringify(history))
      setStorageError(false)
    } catch {
      setStorageError(true)
    }
  }, [history])

  function updateSession(id, update, activate = false) {
    const now = Date.now()
    setHistory(previous => {
      const current = previous.sessions.find(item => item.id === id)
        ?? {id, updatedAt: now, batches: [], messages: []}
      const next = {...update(current), updatedAt: now}
      return {active: activate ? id : previous.active,
        sessions: [next, ...previous.sessions.filter(item => item.id !== id)]}
    })
  }

  function updateBatch(sessionId, batchId, status) {
    updateSession(sessionId, item => ({...item, batches: item.batches.map(
      batch => batch.id === batchId ? {
        ...batch, ...status,
        updatedAt: Object.entries(status).some(([key, value]) => key !== 'documents' && batch[key] !== value) ? Date.now() : batch.updatedAt,
      } : batch)}))
  }

  useEffect(() => {
    if (pending === '[]') return
    let stopped = false
    let timer
    async function poll() {
      await Promise.all(JSON.parse(pending).map(async ([sessionId, batchId, batchMode, kg]) => {
        if (sending.current.has(batchId)) return
        try {
          const result = await api(endpoint(sessionId, batchId, batchMode ?? undefined) + (kg || batchMode === 'session_kg' ? '' : '&details=true'))
          if (!stopped) updateBatch(sessionId, batchId, kg ? {kgStage: result.stage, kgError: result.error} : {...result, pollError: null})
        } catch (error) {
          if (!stopped) updateBatch(sessionId, batchId, kg ? {kgError: error.message} : {pollError: error.message})
        }
      }))
      if (!stopped) timer = setTimeout(poll, 1200)
    }
    poll()
    return () => { stopped = true; clearTimeout(timer) }
  }, [pending])

  useEffect(() => {
    if (!documents || !session) return
    let active = true
    for (const batch of session.batches) {
      if (batch.stage !== 'ready' || batch.documents || batch.mode === 'session_kg') continue
      api(endpoint(session.id, batch.id) + '&details=true').then(result => {
        if (active && result.documents) updateBatch(session.id, batch.id, {documents: result.documents})
      }).catch(() => {})
    }
    return () => { active = false }
  }, [documents, session?.id, session?.batches])

  useEffect(() => {
    const element = transcript.current
    if (element && followLatest.current) element.scrollTop = element.scrollHeight
  }, [session?.id, messages, activeAnswer])

  function rememberScroll() {
    const element = transcript.current
    followLatest.current = element.scrollHeight - element.scrollTop - element.clientHeight < 60
  }

  function switchSession(id) {
    followLatest.current = true
    setQuestion('')
    setOpenGraph(null)
    setMode(history.sessions.find(s => s.id === id)?.mode ?? defaultMode())
    setNotice('')
    setHistory(previous => ({...previous, active: id}))
  }

  async function upload(files) {
    const picked = Array.from(files)
    setUploadOpen(false)
    setDragging(false)
    const valid = picked.filter(file => /\.(pdf|docx?|xlsx?|md|txt|csv|html?)$/i.test(file.name) && file.size > 0)
    setNotice(valid.length < picked.length ? '已跳过空文件或不支持的文件。' : '')
    if (!valid.length) return
    if (valid.length > 8 || batches.length >= 32) {
      setNotice('每批最多 8 份文件，每个会话最多 32 批。')
      return
    }
    const id = session?.id ?? crypto.randomUUID()
    const batch = {mode: 'uploads', kgStage: includeKg ? 'uploading' : null, id: crypto.randomUUID(), files: valid.map(file => file.name), fileSizes: valid.map(file => file.size), createdAt: Date.now(), updatedAt: Date.now(), stage: 'uploading'}
    sending.current.add(batch.id)
    updateSession(id, current => ({...current, mode: current.mode ?? mode, batches: [...current.batches, batch]}), true)
    try {
      await sendFiles(id, batch.id, valid, includeKg)
    } catch (error) {
      updateBatch(id, batch.id, {stage: 'error', error: error.message, kgStage: includeKg ? 'error' : null, kgError: error.message})
    } finally {
      sending.current.delete(batch.id)
    }
  }

  async function ask(event) {
    event.preventDefault()
    const text = question.trim()
    if (!text || (!dual && !ready.length) || asking) return
    const sessionId = session?.id ?? crypto.randomUUID()
    const batchIds = dual ? [] : ready.map(batch => batch.id)
    const turn = {mode, ...(admin && {batchIds}), id: crypto.randomUUID(), text, pending: true}
    followLatest.current = true
    setAsking({sessionId, turnId: turn.id, stage: 'retrieving'})
    updateSession(sessionId, current => ({...current, mode, messages: [...current.messages, turn]}), true)
    setNotice('')
    setQuestion('')

    function finish(result) {
      updateSession(sessionId, current => ({...current, messages: current.messages.map(item =>
        item.id === turn.id ? {...item, ...result, pending: false} : item)}))
    }

    try {
      const result = await streamAnswer(sessionId, {question: text, mode, batches: batchIds},
        event => setAsking(current => {
          if (current?.turnId !== turn.id) return current
          if (event.type === 'answer_text') {
            return {...current, draft: current.draft ? current.draft + '\n' + event.text : event.text}
          }
          return {...current, ...event}
        }))
      finish(result)
    } catch (error) {
      finish({error: error.message})
    } finally {
      setAsking(null)
    }
  }

  return (
    <>
      <div className={admin ? `entry-bar entry-bar-admin${tab === "graphs" ? " entry-bar-graphs" : ""}` : "entry-bar"}>
        <div className="entry-brand"><strong>HydroSafe</strong>{admin && <h1>知识库管理台</h1>}</div>
        {admin && <nav className="admin-nav" aria-label="管理功能">
          {Object.entries({documents:'文档管理', graphs:'知识图谱', chat:'检索调试'}).map(([key,label]) =>
            <button key={key} aria-pressed={tab === key} onClick={() => setTab(key)}>{label}</button>)}
        </nav>}
        <div className="entry-right">
          {admin && tab === 'graphs' && <div className="graph-header-controls">
            {[['cards','关系卡片'], ['layers','关系分层'], ['clusters','连通分组']].map(([value,label]) =>
              <button key={value} type="button" aria-pressed={graphView === value} onClick={() => setGraphView(value)}>{label}</button>)}
            <label className="graph-select">选择文档
              <select value={openGraph || ''} onChange={e => setOpenGraph(e.target.value || null)}>
                <option value="">请选择文档</option>
                {batches.filter(graphReady).flatMap(batch => batch.files.map((name, index) =>
                  <option key={batch.id + index} value={JSON.stringify([batch.id, name])}>{name}</option>))}
              </select>
            </label>
            {openGraph && session && <a href={`/api/online/${session.id}/graphs/${JSON.parse(openGraph)[0]}/html?download=true&source_file=${encodeURIComponent(JSON.parse(openGraph)[1])}`}>导出图谱</a>}
          </div>}
          <a href={admin ? '/workspace' : '/webui'}>{admin ? '进入问答空间' : '打开管理台'} ↗</a>
        </div>
      </div>
      {admin ? querying && <div className="admin-actions"><button type="button" onClick={() => switchSession(null)}>＋ 新建对话</button></div> :
        <Heading title="在线问答"><button type="button" onClick={() => switchSession(null)}>＋ 新建对话</button></Heading>}
      <div className={admin && !querying ? "online-layout documents-layout" : "online-layout"}>
        <section className="panel online-workspace" aria-label={admin ? '管理工作区' : '文档问答'}>
          {admin && querying && <label>检索范围（新对话默认值）
            <select value={mode} disabled={!!asking} onChange={e => {
              const next = e.target.value
              setMode(next)
              try { localStorage.setItem(modeKey, next) } catch { setStorageError(true) }
              if (session) updateSession(session.id, s => ({...s, mode:next}))
            }}>{Object.entries(modeNames).map(([value,label]) => <option key={value} value={value}>{label}</option>)}</select>
          </label>}
          {!admin && <p className="scope-label">检索范围 · {modeNames[mode]}</p>}
          {tab === 'graphs' && (openGraph && session ?
            <React.Suspense fallback={<p role="status">正在加载图谱…</p>}>
              <GraphViewer key={session.id + openGraph} session={session.id} batch={JSON.parse(openGraph)[0]}
                sourceFile={JSON.parse(openGraph)[1]} selectedView={graphView}/>
            </React.Suspense> :
            <p>请选择已导入图谱的文档。</p>)}
          {(documents || (!admin && !dual)) && <><div className="online-upload">
            <div>
              <h2>文档问答</h2>
            </div>
            <button className="primary" type="button" onClick={() => setUploadOpen(true)}>↑ 上传</button>
          </div>
          {uploadOpen && <div className="upload-overlay" onMouseDown={event => {
            if (event.target === event.currentTarget) setUploadOpen(false)
          }}>
            <div className="upload-dialog" role="dialog" aria-modal="true" aria-labelledby="upload-title"
              onKeyDown={event => { if (event.key === 'Escape') setUploadOpen(false) }}>
              <div className="upload-dialog-header">
                <h2 id="upload-title">上传文档</h2>
                <button type="button" aria-label="关闭" onClick={() => setUploadOpen(false)}>×</button>
              </div>
              <label className="kg-import"><input type="checkbox" checked={includeKg} onChange={e => setIncludeKg(e.target.checked)}/>同时导入会话知识图谱</label>
              <input ref={fileInput} type="file" accept={accepted} multiple hidden onChange={event => {
                const files = Array.from(event.target.files)
                event.target.value = ''
                if (files.length) upload(files)
              }} />
              <button type="button" className={dragging ? 'upload-dropzone is-dragging' : 'upload-dropzone'}
                onClick={() => fileInput.current.click()}
                onDragOver={event => { event.preventDefault(); setDragging(true) }}
                onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false) }}
                onDrop={event => { event.preventDefault(); if (event.dataTransfer.files.length) upload(event.dataTransfer.files); else setDragging(false) }}>
                <strong>拖拽文件到这里，或点击选择文件</strong>
                <span>可支持上传PDF、Word、Excel、Markdown、TXT、CSV 或 HTML</span>
              </button>
            </div>
          </div>}
          {!documents && <ol className="online-stages" aria-label="RAG 流程">
            {stages.map((stage, index) => {
              const active = processing ? batches.some(batch => stageIndex[batch.stage] === index) : index === (ready.length ? 3 : 0)
              return <li key={stage} aria-current={active ? 'step' : undefined}>{stage}</li>
            })}
          </ol>}</>}
          {notice && <p className="error" role="alert">{notice}</p>}
          {documents && <section className="document-list" aria-label="已上传文档">
            <div className="document-list-header"><h2>已上传文档</h2>
              <div className="document-filters">
                {[['all','全部'], ['ready','已完成'], ['processing','处理中'], ['error','失败']].map(([value, label]) => {
                  const count = batches.reduce((total, batch) => total + (value === 'all' || (value === 'processing' ? busyStages.has(batch.stage) : batch.stage === value) ? batch.files.length : 0), 0)
                  return <button key={value} type="button" aria-pressed={docFilter === value} onClick={() => setDocFilter(value)}>{label} ({count})</button>
                })}
              </div>
            </div>
            <div className="document-table-scroll"><table className="document-table">
              <thead><tr><th>ID</th><th>文件名</th><th>状态</th><th>长度</th><th>分块</th><th>创建时间</th><th>更新时间</th></tr></thead>
              <tbody>{batches.filter(batch => docFilter === 'all' || (docFilter === 'processing' ? busyStages.has(batch.stage) : batch.stage === docFilter)).flatMap(batch =>
                batch.files.map((name, index) => {
                  const doc = batch.documents?.[index]
                  const status = batch.stage === 'ready' ? '已完成' : batch.stage === 'error' ? '失败' : batch.stage === 'uploading' ? '上传中' : batch.stage === 'parsing' ? '解析中' : '索引中'
                  const date = value => value ? new Date(value).toLocaleString('zh-CN', {hour12: false}) : '—'
                  return <tr key={batch.id + '-' + index}>
                    <td title={doc?.id || batch.id}>{doc?.id || batch.id}</td><td title={name}>{name}</td>
                    <td><span className={'document-status status-' + batch.stage} title={batch.error || batch.pollError || ''}>{status}</span>{batch.kgStage && <small>图谱 {batch.kgStage === 'ready' ? '已完成' : batch.kgStage === 'error' ? '失败' : '处理中'}</small>}</td>
                    <td>{batch.fileSizes?.[index] != null ? (batch.fileSizes[index] / 1024).toFixed(1) + ' KB' : '—'}</td>
                    <td>{doc?.chunks ?? '—'}</td><td>{date(batch.createdAt)}</td><td>{date(batch.updatedAt)}</td>
                  </tr>
                }))}</tbody>
            </table></div>
            {!batches.length && <p className="document-empty">当前会话还没有上传文档</p>}
          </section>}
          {!admin && !dual && !!batches.length && (
            <ul className="online-files" aria-label="文档处理状态" aria-live="polite">
              {batches.flatMap(batch => batch.files.map((name, index) => (
                <li key={`${batch.id}-${index}`}><span>{name}</span>
                  <small>{batch.stage === 'ready' ? '可问答' : (batch.stage === 'cleaning' ? '模型清洗中…' : null) ?? batch.error ?? batch.pollError ?? `${stages[stageIndex[batch.stage]]}中…`}</small>

                  {batch.kgStage && <small>图谱 · {batch.kgError || (graphReady(batch) ? '已就绪' : '处理中')}</small>}
                  {!admin && index === 0 && graphReady(batch) &&
                    <a href={`/workspace?graphSession=${session.id}&graphBatch=${batch.id}`}>查看图谱</a>}
                </li>
              )))}
            </ul>
          )}
          {admin && querying && !dual && !ready.length && <button onClick={() => {setIncludeKg(mode === 'session_kg'); setTab('documents')}}>前往上传问答材料</button>}
          {querying && <>
          <div className="online-messages" ref={transcript} onScroll={rememberScroll} aria-label="对话记录">
            {!messages.length && <p className="online-empty">
              {dual ? '可查询装置图谱、HAZOP 报告和工艺规程。' : ready.length ? '文档已就绪，可以输入问题。' : mode === 'session_kg'
                ? '文档建图完成后，可在文件旁点击「查看批次图谱」。' : '上传文档并完成索引后，即可提问。'}
            </p>}
            {messages.map(turn => {
              const progress = activeAnswer?.turnId === turn.id ? activeAnswer : null
              return (
                <article key={turn.id} className="online-turn">
                  <div className="online-bubble online-bubble-user" aria-label="你的问题">{turn.text}</div>
                  <div className="online-bubble online-bubble-agent" aria-label="Agent 回复">
                    {turn.pending && !progress?.draft ? <div className="online-progress">
                      <span className="online-progress-dot" aria-hidden="true" />
                      <span role="status">{replyStages[progress?.stage] ?? '正在等待回答'}</span>
                      {progress?.stage === 'generating' && progress.count > 0 &&
                        <small>{progress.count} 字待校验</small>}
                    </div> : turn.error ? <p className="error" role="alert">{turn.error}</p> :
                      <div className="online-answer" aria-live="polite">
                        <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml disallowedElements={['img']}
                          components={markdownComponents}>{turn.pending ? progress.draft : turn.answer}</ReactMarkdown>
                      </div>}
                    {admin && turn.batchIds && <details><summary>检索请求</summary>
                      <dl><dt>检索范围</dt><dd>{modeNames[turn.mode]}</dd><dt>批次</dt><dd>{turn.batchIds.join('、') || '装置知识库'}</dd></dl>
                    </details>}
                    {admin && turn.retrieval && <p>KG-RAG · 图谱关系 {turn.retrieval.graph} 条 · 原文片段 {turn.retrieval.documents} 条
                      {!!turn.retrieval.errors?.length && ' · '+turn.retrieval.errors.join('、')+'检索失败'}
                      {turn.status && !['ok','insufficient'].includes(turn.status) && ' · 已回退至检索证据'}
                    </p>}
                    {!!turn.evidence?.length && <ol className="online-references" aria-label="引用来源">
                      {turn.evidence.map((source, index) => <li key={index}>{source.citation && <strong>[{source.citation}] {source.channel === 'graph' ? '图谱' : '原文'}</strong>}
                        <Location source={source} />{source.excerpt && <blockquote>{source.excerpt}</blockquote>}</li>)}
                    </ol>}
                  </div>
                </article>
              )
            })}
          </div>
          <form className="online-composer" onSubmit={ask}>
            <label>你的问题
              <textarea value={question} onChange={event => setQuestion(event.target.value)}
                placeholder={dual ? "输入设备位号或工艺问题" : "输入一个与上传文档相关的问题"} maxLength={256} />
            </label>
            <button className="primary" disabled={!question.trim() || (!dual && !ready.length) || !!asking}>发送问题 →</button>
          </form></>}
        </section>
        {(!admin || querying) && <aside className="panel" aria-label="历史对话">
          <h2>历史对话</h2>
          {storageError && <p role="status">浏览器存储不可用，此次历史仅在当前页面保留。</p>}
          {!history.sessions.length && <p>发起问答或上传文档后，可在此找回会话。</p>}
          <ul className="online-history">
            {history.sessions.map(item => (
              <li key={item.id}>
                <button type="button" aria-current={item.id === history.active ? 'true' : undefined}
                  onClick={() => switchSession(item.id)}>
                  <strong>{item.messages[0]?.text ?? item.batches[0]?.files[0] ?? '新对话'}</strong>
                  <small>{formatDate.format(item.updatedAt)} · {item.messages.length} 轮问答</small>
                </button>
              </li>
            ))}
          </ul>
        </aside>}
      </div>
    </>
  )
}
