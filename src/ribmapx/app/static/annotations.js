import { clamp, ribAt } from './film.js'

// One history per film. Detector geometry stays immutable, a review is separate.
const entry = (box) => ({ decision: box.source === 'manual' ? null : 'pending', note: '' })
export class BoxHistory {
  constructor(study) {
    this.study = study
    this.boxes = study.data.boxes
    study.reviews = this.boxes.map(entry)
    study.lines = []
    study.draft = { indication: '', technique: '', comparison: '', findings: '', impression: '' }
    study.calibration = study.spacing?.source ? study.spacing : null
    this.past = []
    this.future = []
    this.markSaved()
  }

  signature() {
    const { lines, calibration, reviews, draft } = this.study
    return JSON.stringify([this.boxes, lines, calibration, reviews, draft])
  }
  markSaved() {
    this.saved = this.signature()
  }
  get dirty() {
    return this.signature() !== this.saved
  }

  edit(index, rect) {
    const before = this.boxes[index]
    if (before ? before.source !== 'manual' : !rect || index !== this.boxes.length) return false
    if (before && rect && before.xyxy.every((v, i) => v === rect[i])) return false
    let after
    if (rect) {
      const [x, y, r, b] = rect
      after = { xyxy: rect, source: 'manual', rib: ribAt(this.study, (x + r) / 2, (y + b) / 2) }
    }
    return this.record({
      kind: 'box',
      index,
      before,
      after,
      row: this.study.reviews[index] ?? entry(after),
    })
  }
  measure(index, after) {
    const before = this.study.lines[index]
    if (!before && !after) return false
    if (before && after && before.every((x, i) => x === after[i])) return false
    return this.record({ kind: 'line', index, before, after })
  }
  calibrate(after, index) {
    return this.record({ kind: 'calibration', index, before: this.study.calibration, after })
  }
  decide(index, answer) {
    const before = this.study.reviews[index]?.decision
    if (!before || !['accepted', 'rejected', 'pending'].includes(answer)) return false
    return this.record({ kind: 'review', index, before, after: answer === before ? 'pending' : answer })
  }
  record(change) {
    this.apply(change, true)
    this.future.length = 0
    this.past.push(change)
    if (this.past.length > 100) this.past.shift()
    return true
  }

  step(redo) {
    const from = redo ? this.future : this.past
    const to = redo ? this.past : this.future
    const change = from.pop()
    if (!change) return
    to.push(change)
    return this.apply(change, redo)
  }

  apply({ kind, index, before, after, row }, forward) {
    const prev = forward ? before : after
    const next = forward ? after : before
    if (kind === 'review') this.study.reviews[index].decision = next
    else if (kind === 'calibration') this.study.calibration = next
    else {
      const items = kind === 'box' ? this.boxes : this.study.lines
      items.splice(index, prev ? 1 : 0, ...(next ? [next] : []))
      if (kind === 'box' && (!prev || !next))
        this.study.reviews.splice(index, prev ? 1 : 0, ...(next ? [row] : []))
    }
    return { kind, index: next || kind === 'calibration' ? index : null }
  }
}

export function handleAt([l, t, r, b], [x, y], tolerance) {
  const inside = x >= l && x <= r && y >= t && y <= b
  const dx = Math.min(Math.abs(x - l), Math.abs(x - r))
  const dy = Math.min(Math.abs(y - t), Math.abs(y - b))
  // Keep the center usable for moving small rectangles even when handle targets overlap.
  if (inside && (dx > (r - l) / 3 || dy > (b - t) / 3)) return 'move'
  if (dx <= tolerance && dy <= tolerance)
    return (y < (t + b) / 2 ? 'n' : 's') + (x < (l + r) / 2 ? 'w' : 'e')
  return inside ? 'move' : null
}

export function adjustBox([l, t, r, b], handle, dx, dy, { width, height }) {
  dx = Math.round(dx)
  dy = Math.round(dy)
  if (handle === 'move') {
    dx = clamp(dx, -l, width - r)
    dy = clamp(dy, -t, height - b)
    return [l + dx, t + dy, r + dx, b + dy]
  }
  if (handle.includes('w')) l = clamp(l + dx, 0, r - 2)
  else r = clamp(r + dx, l + 2, width)
  if (handle.includes('n')) t = clamp(t + dy, 0, b - 2)
  else b = clamp(b + dy, t + 2, height)
  return [l, t, r, b]
}
