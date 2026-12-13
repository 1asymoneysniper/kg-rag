import React, {useMemo, useState} from 'react'
import CanvasGraph from './CanvasGraph'
import {previewPositions} from './previewLayouts'
import './explorer.css'

const kindNames = {EQU:'设备', EQUN:'设备位号', MAT:'物料', ACT:'措施', SAT:'状态', RES:'后果', CAU:'原因'}
function subgraph(data, focus, hops) {
  if (!focus) return data
  const included = new Set([focus])
  for (let depth = 0; depth < hops; depth++) {
    const frontier = new Set(included)
    for (const {head, tail} of data.edges) {
      if (frontier.has(head)) included.add(tail)
      if (frontier.has(tail)) included.add(head)
    }
  }
  return {
    nodes: data.nodes.filter(node => included.has(node.id)),
    edges: data.edges.filter(edge => included.has(edge.head) && included.has(edge.tail)),
  }
}

export default function GraphExplorer({data, entityName, initialLayout = 'layers', layout: controlledLayout}) {
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState('')
  const [hops, setHops] = useState(2)
  const initialFocus = data.nodes.find(node => node.name === entityName)?.id ?? null
  const [focus, setFocus] = useState(initialFocus)
  const [selected, setSelected] = useState(initialFocus)
  const [localLayout, setLayout] = useState(initialLayout)
  const layout = controlledLayout ?? localLayout
  const names = useMemo(() => new Map(data.nodes.map(node => [node.id, node])), [data])
  const visible = useMemo(() => subgraph(data, focus, hops), [data, focus, hops])
  const positions = useMemo(() => previewPositions(visible, focus, layout), [visible, focus, layout])
  const term = query.trim().toLocaleLowerCase()
  const matches = data.nodes.filter(node => (!kind || node.kind === kind) && node.name.toLocaleLowerCase().includes(term))
  const links = visible.edges.filter(edge => edge.head === selected || edge.tail === selected)
  const entity = names.get(selected)

  function openNode(id) {
    setFocus(id)
    setSelected(id)
  }

  return <div className="graph-view-host"><div className="graph-explorer">
    <aside className="side nodes" aria-label="实体浏览">
      <h2>实体浏览</h2>
      <label>搜索实体<input type="search" value={query} onChange={event => setQuery(event.target.value)} placeholder="名称或设备位号" /></label>
      <label>实体类型<select value={kind} onChange={event => setKind(event.target.value)}>
        <option value="">全部类型</option>
        {Object.entries(kindNames).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select></label>
      <p className="muted">显示 {Math.min(50, matches.length)} / {matches.length} 个匹配实体</p>
      <ul>{matches.slice(0, 50).map(node => <li key={node.id}>
        <button aria-pressed={selected === node.id} onClick={() => openNode(node.id)}>
          <span>{node.name}</span><small>{kindNames[node.kind] ?? node.kind}</small>
        </button>
      </li>)}</ul>
    </aside>
    <section className={`stage stage--${layout}`} aria-label="知识图谱">
      <header className="stage-head">
        <div><h1>{focus ? names.get(focus).name : '知识图谱'}</h1>
          <p>{visible.nodes.length.toLocaleString()} 个实体 · {visible.edges.length.toLocaleString()} 条关系</p></div>
        <div className="controls">
          <label>邻居深度<select value={hops} onChange={event => {setHops(Number(event.target.value)); setSelected(focus)}}>
            <option value={1}>1 跳</option><option value={2}>2 跳</option>
          </select></label>
          <button type="button" disabled={!focus} onClick={() => {setFocus(null); setSelected(null)}}>显示全图</button>
        </div>
      </header>
      {!controlledLayout && <div className="layout-switch" role="group" aria-label="画布布局">
        <button aria-pressed={layout === 'layers'} onClick={() => setLayout('layers')}>关系分层</button>
        <button aria-pressed={layout === 'clusters'} onClick={() => setLayout('clusters')}>连通分组</button>
      </div>}
      <CanvasGraph key={`${focus ?? 'all'}/${hops}/${layout}`} data={visible} initialActive={selected}
        positions={positions} dark={layout === 'clusters'}
        onSelect={setSelected} showSearch={false} unavailable={<p>当前浏览器无法创建二维画布。</p>}/>
    </section>
    <aside className="side detail" aria-label="实体详情">
      <h2>实体详情</h2>
      {entity ? <>
        <h3>{entity.name}</h3><p className="muted">{kindNames[entity.kind] ?? entity.kind} · {entity.kind}</p>
        <h2>可见关系 <small>{links.length}</small></h2>
        {!links.length && <p className="muted">当前视图中无关联关系。</p>}
        <ul>{links.map(({head, tail, label}, index) => {
          const outgoing = head === selected
          const other = names.get(outgoing ? tail : head)
          return <li key={index}><button onClick={() => openNode(other.id)}>
            <small>{outgoing ? '指向' : '来自'} · {label}</small><span>{other.name}</span>
          </button></li>
        })}</ul>
      </> : <p className="muted">选择实体以查看类型和关系方向。</p>}
    </aside>
  </div></div>
}
