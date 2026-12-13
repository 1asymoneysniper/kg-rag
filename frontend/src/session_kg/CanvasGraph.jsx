import React, {useEffect, useMemo, useRef, useState} from 'react'

const width = 900
const height = 440
const center = {x: width / 2, y: height / 2}
const colors = {EQU: '#176f79', EQUN: '#2163a0', MAT: '#93651a', SAT: '#8c4b85', ACT: '#458044'}

export default function CanvasGraph({data, unavailable, initialActive = null, onSelect, showSearch = true, positions, dark = false}) {
  const canvas = useRef(null)
  const gesture = useRef(null)
  const [view, setView] = useState({x: 0, y: 0, scale: 1})
  const [active, setActive] = useState(initialActive)
  const [moved, setMoved] = useState({})
  const [failed, setFailed] = useState(false)
  const [search, setSearch] = useState('')
  const nodes = useMemo(() => new Map(data.nodes.map((node, index) => {
    const radius = node.id === initialActive ? 0 : 196 * Math.sqrt((index + 1) / data.nodes.length)
    const angle = index * 2.39996
    const position = positions?.get(node.id) ?? {x: Math.cos(angle) * radius, y: Math.sin(angle) * radius}
    return [node.id, {...node, ...position}]
  })), [data, initialActive, positions])
  const linked = data.edges.filter(edge => edge.head === active || edge.tail === active)
  const highlighted = new Set(linked.flatMap(edge => [edge.head, edge.tail]))
  if (active) highlighted.add(active)
  const matches = search.trim() ? data.nodes.filter(node =>
    node.name.toLowerCase().includes(search.trim().toLowerCase())).slice(0, 12) : []

  function point(id) {
    const p = moved[id] ?? nodes.get(id)
    return {x: center.x + view.x + p.x * view.scale, y: center.y + view.y + p.y * view.scale}
  }

  useEffect(() => {
    const ctx = canvas.current?.getContext('2d')
    if (!ctx) {
      setFailed(true)
      return
    }
    ctx.clearRect(0, 0, width, height)
    const detail = Boolean(positions) && nodes.size <= 30
    const uncluttered = nodes.size <= 30
    const nodeRadius = id => active === id ? (detail ? 8.5 : 6) : detail ? 6 : (positions && !uncluttered ? 2.25 : 3)
    for (const edge of data.edges) {
      const from = point(edge.head)
      const to = point(edge.tail)
      const selected = active === edge.head || active === edge.tail
      const angle = Math.atan2(to.y - from.y, to.x - from.x)
      const tipX = to.x - Math.cos(angle) * (nodeRadius(edge.tail) + 1)
      const tipY = to.y - Math.sin(angle) * (nodeRadius(edge.tail) + 1)
      ctx.strokeStyle = dark ? (selected ? '#78d9d1' : active ? '#476978' : '#597c92') :
        (selected ? '#176f79' : active ? '#becbd3' : '#9db0ba')
      ctx.lineWidth = selected ? 1.8 : 0.8
      ctx.beginPath()
      ctx.moveTo(from.x, from.y)
      ctx.lineTo(tipX, tipY)
      for (const offset of [-0.5, 0.5]) {
        ctx.moveTo(tipX, tipY)
        ctx.lineTo(tipX - Math.cos(angle + offset) * 5, tipY - Math.sin(angle + offset) * 5)
      }
      ctx.stroke()
    }
    for (const node of nodes.values()) {
      const p = point(node.id)
      ctx.beginPath()
      ctx.fillStyle = dark ? (active === node.id ? '#abfff5' : highlighted.has(node.id) ? '#72ded6' : '#80a6c7') :
        (active && !highlighted.has(node.id) ? '#cbd5df' : colors[node.kind] ?? '#715e82')
      ctx.arc(p.x, p.y, nodeRadius(node.id), 0, 2 * Math.PI)
      ctx.fill()
    }
    const labelScale = detail ? Math.min(1.8, Math.max(1, 740 / canvas.current.clientWidth)) : 1
    ctx.font = `${detail ? 600 : 400} ${14 * labelScale}px system-ui, sans-serif`
    for (const id of detail ? nodes.keys() : highlighted) {
      const p = point(id)
      const label = nodes.get(id).name
      const maxText = 164 * labelScale
      const labelWidth = Math.min(maxText, ctx.measureText(label).width) + 14 * labelScale
      const x = detail ? Math.max(2, Math.min(width - labelWidth - 2, p.x - labelWidth / 2)) : p.x + 6
      const y = detail ? Math.min(height - 24 * labelScale, p.y + 12) : p.y - 12
      ctx.fillStyle = dark ? '#1b3549' : '#fff'
      ctx.beginPath()
      ctx.roundRect(x, y, labelWidth, 23 * labelScale, 6)
      ctx.fill()
      ctx.strokeStyle = dark ? '#426780' : '#d8e4e5'
      ctx.lineWidth = 1
      ctx.stroke()
      ctx.fillStyle = dark ? '#edf8ff' : '#183543'
      ctx.fillText(label, x + 7 * labelScale, y + 16 * labelScale, maxText)
    }
  })

  function pointer(event) {
    const rect = event.currentTarget.getBoundingClientRect()
    return {x: (event.clientX - rect.left) * width / rect.width,
      y: (event.clientY - rect.top) * height / rect.height}
  }

  function start(event) {
    if (event.button !== 0) return
    const p = pointer(event)
    let closest = null
    let distance = 9
    for (const id of nodes.keys()) {
      const n = point(id)
      const delta = Math.hypot(n.x - p.x, n.y - p.y)
      if (delta < distance) {
        closest = id
        distance = delta
      }
    }
    setActive(closest)
    onSelect?.(closest)
    gesture.current = {node: closest, point: p}
    event.currentTarget.setPointerCapture(event.pointerId)
  }

  function drag(event) {
    if (!gesture.current) return
    const p = pointer(event)
    const {node, point: last} = gesture.current
    if (node) {
      setMoved(previous => ({...previous, [node]: {
        x: (p.x - center.x - view.x) / view.scale, y: (p.y - center.y - view.y) / view.scale,
      }}))
    } else {
      setView(previous => ({...previous, x: previous.x + p.x - last.x, y: previous.y + p.y - last.y}))
    }
    gesture.current.point = p
  }

  function zoom(factor) {
    setView(previous => ({...previous, scale: Math.min(12, Math.max(0.5, previous.scale * factor))}))
  }

  if (failed) return unavailable
  return <div className="graph-canvas-2d">
    <div role="group" aria-label="图谱缩放">
      <button type="button" onClick={() => zoom(1.3)}>放大</button>
      <button type="button" onClick={() => zoom(1 / 1.3)}>缩小</button>
      <button type="button" onClick={() => setView({x: 0, y: 0, scale: 1})}>查看全图</button>
    </div>
    {showSearch && <label>查找实体 <input value={search} onChange={event => setSearch(event.target.value)} /></label>}
    {!!matches.length && <ul className="graph-entities">
      {matches.map(node => <li key={node.id}><button type="button" onClick={() => {
        const p = moved[node.id] ?? nodes.get(node.id)
        setActive(node.id)
        setView({x: -p.x * 2, y: -p.y * 2, scale: 2})
        setSearch('')
      }}>{node.name} · {node.kind}</button></li>)}
    </ul>}
    <canvas ref={canvas} width={width} height={height} aria-label="知识图谱二维画布" role="img"
      onPointerDown={start} onPointerMove={drag}
      onLostPointerCapture={() => {gesture.current = null}} />
    {!onSelect && active && <section aria-label="选中实体">
      <strong>{nodes.get(active).name} · {nodes.get(active).kind}</strong>
      {linked.length ? <ul>{linked.map(({head, tail, label}, index) =>
        <li key={index}>{nodes.get(head).name} → {label} → {nodes.get(tail).name}</li>)}</ul> :
        <p>该实体没有关联关系。</p>}
    </section>}
  </div>
}
