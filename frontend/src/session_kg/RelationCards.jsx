import React, {useMemo, useState} from 'react'
import {Location} from '../shared'

const kinds = {EQU: '设备', EQUN: '设备位号', MAT: '物料', ACT: '措施', SAT: '状态', RES: '后果', CAU: '原因'}

function HighlightedText({text, proof}) {
  const chars = Array.from(text)
  const ranges = [[proof[1], proof[2]], [proof[3], proof[4]]]
    .filter(([start, end]) => Number.isInteger(start) && Number.isInteger(end))
    .sort((a, b) => a[0] - b[0])
  const result = []
  let cursor = 0
  for (const [start, end] of ranges) {
    if (start > cursor) result.push(chars.slice(cursor, start).join(''))
    if (end > cursor) result.push(<mark key={start + '-' + end}>{chars.slice(Math.max(start, cursor), end).join('')}</mark>)
    cursor = Math.max(cursor, end)
  }
  result.push(chars.slice(cursor).join(''))
  return result
}

export default function RelationCards({data}) {
  const [search, setSearch] = useState('')
  const [relation, setRelation] = useState('')
  const [selected, setSelected] = useState(null)
  const [edgeIndex, setEdgeIndex] = useState(0)
  const [page, setPage] = useState(0)
  const nodes = useMemo(() => new Map(data.nodes.map(node => [node.id, node])), [data])
  const chunks = useMemo(() => new Map(data.chunks.map(chunk => [chunk.id, chunk])), [data])
  const edges = data.edges.filter(edge => !relation || edge.label === relation)
  const term = search.trim().toLocaleLowerCase()
  const matches = data.nodes.filter(node =>
    (!relation || edges.some(edge => edge.head === node.id || edge.tail === node.id)) &&
    [node.name, ...(node.aliases || [])].some(name => name.toLocaleLowerCase().includes(term)))
    .sort((a, b) => edges.filter(edge => edge.head === b.id || edge.tail === b.id).length -
      edges.filter(edge => edge.head === a.id || edge.tail === a.id).length)
  const current = matches.find(node => node.id === selected) || matches[0]
  const links = current ? edges.filter(edge => edge.head === current.id || edge.tail === current.id) : []
  const active = links[edgeIndex] || links[0]
  const proofs = active?.evidence ?? (data.mentions || []).filter(item => item.node === current?.id)
    .map(item => [item.chunk, item.start, item.end])

  function selectNode(id) {
    setSelected(id)
    setEdgeIndex(0)
    setPage(0)
  }

  return <div className="relation-cards">
    <div className="relation-filters">
      <label>搜索实体<input type="search" value={search} onChange={event => {setSearch(event.target.value); setSelected(null); setPage(0); setEdgeIndex(0)}} placeholder="按实体名称、别名或位号搜索"/></label>
      <label>关系类别<select value={relation} onChange={event => {setRelation(event.target.value); setSelected(null); setPage(0); setEdgeIndex(0)}}>
        <option value="">全部关系</option>{[...new Set(data.edges.map(edge => edge.label))].map(label => <option key={label}>{label}</option>)}
      </select></label>
      <button type="button" onClick={() => {setSearch(''); setRelation(''); setSelected(null); setPage(0); setEdgeIndex(0)}}>重置</button>
    </div>
    <div className="relation-columns">
      <aside className="relation-panel relation-entities"><h2>实体 · {matches.length}</h2>
        {matches.map(node => <button key={node.id} type="button" aria-pressed={node.id === current?.id} onClick={() => selectNode(node.id)}>
          <span>{node.name}</span><small>{kinds[node.kind] || node.kind}</small>
        </button>)}
      </aside>
      <section className="relation-panel relation-map">
        <h2>{current ? `${current.name} · ${links.length} 条相连关系` : '没有匹配实体'}</h2>
        {current && <svg className="relation-diagram" viewBox="0 0 760 554" role="img" aria-label={`${current.name}的关系图`}>
          <defs><marker id="relation-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
            <path d="M0 0 L10 5 L0 10 Z" fill="#6b8d7c"/>
          </marker></defs>
          {links.slice(page * 8, page * 8 + 8).map((edge, index, visible) => {
            const outgoing = edge.head === current.id
            const other = nodes.get(outgoing ? edge.tail : edge.head)
            if (!other) return null
            const side = index % 2 === 0 ? -1 : 1
            const x = 380 + side * 278
            const count = Math.ceil((visible.length - index % 2) / 2)
            const y = 277 + (Math.floor(index / 2) - (count - 1) / 2) * 133
            const start = [380 + side * 92, 277]
            const end = [x - side * 92, y]
            const [from, to] = outgoing ? [start, end] : [end, start]
            const midX = (start[0] + end[0]) / 2
            const midY = (277 + y) / 2
            const lines = other.name.length > 11 ? [other.name.slice(0, 11), other.name.length > 22 ? other.name.slice(11, 21) + '…' : other.name.slice(11)] : [other.name]
            return <g key={page * 8 + index}>
              <line x1={from[0]} y1={from[1]} x2={to[0]} y2={to[1]} stroke={active === edge ? '#19563f' : '#9db5a8'}
                strokeWidth={active === edge ? 3 : 1.8} markerEnd="url(#relation-arrow)"/>
              <g className="relation-diagram-action" role="button" tabIndex={0} aria-label={`查看关系 ${edge.label} 的证据`}
                onClick={() => setEdgeIndex(page * 8 + index)} onKeyDown={event => {if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); setEdgeIndex(page * 8 + index)}}}>
                <rect x={midX - 25} y={midY - 14} width="50" height="28" rx="8" stroke={active === edge ? '#19563f' : '#a9c5b6'} fill={active === edge ? '#d1e4d8' : '#fff'}/>
                <text x={midX} y={midY + 5} textAnchor="middle" fill="#19563f" fontSize="15">{edge.label}</text>
              </g>
              <g className="relation-diagram-action" role="button" tabIndex={0} aria-label={`查看实体 ${other.name}`}
                onClick={() => selectNode(other.id)} onKeyDown={event => {if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); selectNode(other.id)}}}>
                <title>{other.name}</title><rect x={x - 92} y={y - 32} width="184" height="64" rx="12" stroke="#86ac98" fill="#fff"/>
                {lines.map((line, i) => <text key={i} x={x} y={y + (lines.length === 1 ? -4 : -11 + i * 17)} textAnchor="middle" fill="#19563f" fontSize={lines.length === 1 ? 16 : 14} fontWeight="600">{line}</text>)}
                <text x={x} y={y + 23} textAnchor="middle" fill="#58766a" fontSize="13">{kinds[other.kind] || other.kind} · {other.kind}</text>
              </g>
            </g>
          })}
          <g><title>{current.name}</title><rect x="288" y="245" width="184" height="64" rx="12" fill="#19563f"/>
            {(current.name.length > 11 ? [current.name.slice(0, 11), current.name.length > 22 ? current.name.slice(11, 21) + '…' : current.name.slice(11)] : [current.name]).map((line, i, lines) =>
              <text key={i} x="380" y={277 + (lines.length === 1 ? -4 : -11 + i * 17)} textAnchor="middle" fill="#fff" fontSize={lines.length === 1 ? 16 : 14} fontWeight="600">{line}</text>)}
            <text x="380" y="300" textAnchor="middle" fill="#d5e9dc" fontSize="13">{kinds[current.kind] || current.kind} · {current.kind}</text>
          </g>
        </svg>}
        {links.length > 8 && <div className="relation-pagination">
          <button type="button" disabled={page === 0} onClick={() => {setPage(page - 1); setEdgeIndex((page - 1) * 8)}}>上一页</button>
          <span>{page + 1} / {Math.ceil(links.length / 8)}</span>
          <button type="button" disabled={(page + 1) * 8 >= links.length} onClick={() => {setPage(page + 1); setEdgeIndex((page + 1) * 8)}}>下一页</button>
        </div>}
      </section>
      <aside className="relation-panel relation-evidence"><h2>关系与原文证据</h2>
        {active && <h3>{nodes.get(active.head)?.name} → {active.label} → {nodes.get(active.tail)?.name}</h3>}
        {!proofs.length && <p>当前实体没有原文证据。</p>}
        {proofs.map((proof, index) => {
          const chunk = chunks.get(proof[0])
          if (!chunk) return null
          return <div key={index}><strong>{chunk.source.source_file}</strong><Location source={chunk.source}/>
            <blockquote><HighlightedText text={chunk.text} proof={proof}/></blockquote></div>
        })}
      </aside>
    </div>
  </div>
}
