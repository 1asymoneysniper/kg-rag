import React, {useEffect, useState} from 'react'
import {api, Location} from '../shared'
import GraphExplorer from './GraphExplorer'
import RelationCards from './RelationCards'

export default function GraphViewer({session, batch, selectedView, sourceFile, review=false}) {
  const [index, setIndex] = useState(0)
  const [result, setResult] = useState(null)
  const [localView, setView] = useState('cards')
  const view = selectedView ?? localView
  const path = `online/${session}/graphs/${batch}`
  const params = new URLSearchParams()
  if (sourceFile != null) params.set('source_file', sourceFile)
  const query = params.size ? `?${params}` : ''
  useEffect(() => {
    let active = true
    setResult(null)
    api(path + query + (query ? '&' : '?') + 'details=true').then(data => {if (active) setResult({data})},
      error => {if (active) setResult({error:error.message})})
    return () => {active = false}
  }, [path, query])
  if (!result) return <p>正在读取文档图谱…</p>
  if (result.error) return <p role="alert">{result.error}</p>
  const chunks = result.data.chunks || []
  const html = `/api/${path}/html`
  return <>
    {review && chunks[index] && <details>
      <summary>原文预览 · {chunks.length} 个分块</summary>
      <p>
        <button disabled={!index} onClick={()=>setIndex(index-1)}>上一块</button>
        <span>　{index+1} / {chunks.length}　</span>
        <button disabled={index+1>=chunks.length} onClick={()=>setIndex(index+1)}>下一块</button>
      </p>
      <Location source={chunks[index].source}/>
      <blockquote style={{whiteSpace:'pre-wrap',overflowWrap:'anywhere'}}>{chunks[index].text}</blockquote>
    </details>}
    {selectedView == null && <div className="batch-graph-controls" role="group" aria-label="图谱视图">
      <button type="button" aria-pressed={view === 'cards'} onClick={() => setView('cards')}>关系卡片</button>
      <button type="button" aria-pressed={view === 'layers'} onClick={() => setView('layers')}>关系分层</button>
      <button type="button" aria-pressed={view === 'clusters'} onClick={() => setView('clusters')}>连通分组</button>
      <a href={`${html}${query ? query + "&" : "?"}download=true`}>导出交互式 HTML</a>
    </div>}
    {view === 'cards' ? <RelationCards data={result.data}/> : <GraphExplorer data={result.data} layout={view}/>}
  </>
}
