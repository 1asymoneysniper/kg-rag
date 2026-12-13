// Coordinates share the canvas origin at its center.
export function previewPositions(data, focus, layout) {
  const neighbors = new Map(data.nodes.map(node => [node.id, []]))
  for (const {head, tail} of data.edges) {
    neighbors.get(head).push({id: tail, direction: 1})
    neighbors.get(tail).push({id: head, direction: -1})
  }

  const positions = new Map()
  const isolated = []
  const components = []
  const visited = new Set()
  const byDegree = [...neighbors.keys()].sort((a, b) => neighbors.get(b).length - neighbors.get(a).length)
  const order = focus ? [focus, ...byDegree.filter(id => id !== focus)] : byDegree
  for (const root of order) {
    if (visited.has(root)) continue
    visited.add(root)
    const component = [{id: root, depth: 0, side: 0}]
    for (const parent of component) {
      for (const {id, direction} of neighbors.get(parent.id)) {
        if (visited.has(id)) continue
        visited.add(id)
        component.push({id, depth: parent.depth + 1, side: parent.side || direction})
      }
    }
    if (!focus && component.length === 1) isolated.push(root)
    else components.push(component)
  }

  function place(component, x, y, w, h) {
    const groups = new Map()
    for (const node of component) {
      const layer = layout === 'layers' ? node.depth * node.side : node.depth
      if (!groups.has(layer)) groups.set(layer, [])
      groups.get(layer).push(node.id)
    }
    const nodeCount = component.length
    for (const [level, ids] of groups) {
      for (const [index, id] of ids.entries()) {
        if (layout === 'layers') {
          const depth = Math.max(1, ...[...groups.keys()].map(Math.abs))
          positions.set(id, {x: x + level * w / (2 * depth), y: y + h * ((index + .5) / ids.length - .5)})
        } else {
          const distance = level ? Math.sqrt(level / Math.max(...groups.keys())) : 0
          const angle = index * 2 * Math.PI / ids.length - Math.PI / 2 + level * .4
          const spread = focus || nodeCount > 4 ? 1 : .68
          positions.set(id, {x: x + Math.cos(angle) * w * .5 * distance * spread,
            y: y + Math.sin(angle) * h * .5 * distance * spread})
        }
      }
    }
  }

  function pack(items, x, y, w, h) {
    if (!items.length) return
    if (items.length === 1) {
      place(items[0], x + w / 2, y + h / 2, w * .76, h * .74)
      return
    }
    // Split by entity count so large components get proportionally more space.
    const total = items.reduce((sum, item) => sum + item.length, 0)
    let split = 1
    let count = items[0].length
    while (split < items.length - 1 && count + items[split].length / 2 < total / 2) {
      count += items[split++].length
    }
    const ratio = count / total
    if (w >= h) {
      pack(items.slice(0, split), x, y, w * ratio, h)
      pack(items.slice(split), x + w * ratio, y, w * (1 - ratio), h)
    } else {
      pack(items.slice(0, split), x, y, w, h * ratio)
      pack(items.slice(split), x, y + h * ratio, w, h * (1 - ratio))
    }
  }

  const graphHeight = isolated.length && components.length ? 286 : 406
  pack(components.sort((a, b) => b.length - a.length), -428, -203, 856, graphHeight)
  const cloudHeight = components.length ? 94 : 396
  const columns = Math.max(1, Math.ceil(Math.sqrt(isolated.length * 816 / cloudHeight)))
  const rows = Math.ceil(isolated.length / columns)
  isolated.forEach((id, index) => positions.set(id, {
    x: -408 + ((index % columns) + .5) * 816 / columns,
    y: 200 - cloudHeight + (Math.floor(index / columns) + .5) * cloudHeight / rows,
  }))
  return positions
}
