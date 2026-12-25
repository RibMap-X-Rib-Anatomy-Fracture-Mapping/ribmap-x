import { reduced, ribs } from './atlas.js'
import { windowedImage } from './windowing.js'
import { paintLines } from './measurement.js'
import { findings } from './findings.js'

export const $ = (id) => document.getElementById(id)
export const number = (i) => String(i + 1).padStart(2, '0')
export const clamp = (x, min, max) => Math.min(max, Math.max(x, min))
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)
export const frameColor = { detector: '#ffa274', manual: '#65e4bf', illustration: '#c0acff' }
const loadPng = async (data) => {
  const img = new Image()
  img.src = 'data:image/png;base64,' + data
  await img.decode()
  return img
}
export function canvas(w, h) {
  const el = document.createElement('canvas')
  el.width = w
  el.height = h
  return el
}

// Keep a separate bitmap per sigmoid channel, including intersections.
async function maskLayer(data) {
  const img = await loadPng(data),
    w = img.width,
    h = img.height
  const layer = canvas(w, h),
    ctx = layer.getContext('2d', { willReadFrequently: true })
  ctx.drawImage(img, 0, 0)
  const image = ctx.getImageData(0, 0, w, h),
    pixels = image.data
  const bits = new Uint8Array(w * h)
  let count = 0
  for (let i = 0; i < bits.length; i++) {
    bits[i] = pixels[4 * i] === 255
    count += bits[i]
  }
  for (let i = 0; i < bits.length; i++) {
    const edge =
      !bits[i - w] || !bits[i + w] || i % w === 0 || i % w === w - 1 || !bits[i - 1] || !bits[i + 1]
    pixels[i * 4] = 135
    pixels[i * 4 + 1] = 203
    pixels[i * 4 + 2] = 234
    pixels[i * 4 + 3] = bits[i] ? (edge ? 245 : 112) : 0
  }
  ctx.putImageData(image, 0, 0)
  const highlight = canvas(w, h),
    hi = highlight.getContext('2d')
  for (let i = 0; i < bits.length; i++) {
    pixels[i * 4] = 255
    pixels[i * 4 + 1] = 161
    pixels[i * 4 + 2] = 103
    if (pixels[i * 4 + 3] === 112) pixels[i * 4 + 3] = 155
  }
  hi.putImageData(image, 0, 0)
  return { layer, highlight, bits, count }
}

export async function decodeStudy(data, reference = false) {
  if (reference) Object.assign(data, { masks: [], labels: ribs, boxes: [] })
  else data.boxes = findings(data)
  const mismatch = 'Dữ liệu phim và lớp phủ không khớp.'
  const segmented = !reference && data.segmentation === 'ok'
  if (!segmented) {
    if (!reference && !['failed', 'unavailable'].includes(data.segmentation)) throw Error(mismatch)
    data.masks ??= []
    if (data.labels == null || (Array.isArray(data.labels) && !data.labels.length))
      data.labels = ribs
    data.restore = null
  }
  if (
    !Array.isArray(data.masks) ||
    data.masks.length !== (segmented ? ribs.length : 0) ||
    !Array.isArray(data.labels) ||
    data.labels.length !== ribs.length ||
    data.labels.some((name, i) => name !== ribs[i])
  )
    throw Error(mismatch)
  const grid = segmented ? data.geometry?.resized_shape : [1, 1]
  if (!Array.isArray(grid) || grid.length !== 2 || !grid.every((n) => Number.isInteger(n) && n > 0))
    throw Error(mismatch)
  const [h, w] = grid
  const validAxis = (axis, length, bound) =>
    Array.isArray(axis) &&
    axis.length === length &&
    axis.every((n) => Number.isInteger(n) && n >= 0 && n < bound)
  if (
    segmented &&
    (!validAxis(data.restore?.x, data.width, w) || !validAxis(data.restore?.y, data.height, h))
  )
    throw Error(mismatch)
  const spacing = data.display?.spacing
  const tone = data.display ? windowedImage(data) : null
  const [image, masks] = await Promise.all([
    tone?.canvas ?? loadPng(data.image),
    Promise.all(data.masks.map(maskLayer)),
  ])
  if (
    image.width !== data.width ||
    image.height !== data.height ||
    masks.some((m) => m.layer.width !== w || m.layer.height !== h)
  )
    throw Error(mismatch)
  const all = canvas(w, h)
  for (const m of masks) all.getContext('2d').drawImage(m.layer, 0, 0)
  delete data.display
  delete data.image
  return { data, image, masks, all, tone, spacing }
}

export function ribAt(study, x, y, visible = null) {
  const { data, masks, all } = study
  if (!data.restore || x < 0 || x >= data.width || y < 0 || y >= data.height) return null
  const k = data.restore.y[Math.floor(y)] * all.width + data.restore.x[Math.floor(x)]
  let hit = null
  for (let i = 0; i < masks.length; i++) {
    if (!masks[i].bits[k] || (visible && !visible.has(ribs[i]))) continue
    if (hit) return null
    hit = ribs[i]
  }
  return hit
}

export function thumbnail(study, box) {
  const thumb = canvas(180, 138),
    ctx = thumb.getContext('2d')
  const [x, y, r, b] = box.xyxy
  const s = Math.min(104 / (r - x), 80 / (b - y))
  ctx.fillStyle = '#111'
  ctx.fillRect(0, 0, 180, 138)
  ctx.translate(90, 69)
  ctx.scale(s, s)
  ctx.translate(-(x + r) / 2, -(y + b) / 2)
  ctx.drawImage(study.image, 0, 0)
  ctx.strokeStyle = frameColor[box.source]
  ctx.lineWidth = 2.7 / s
  ctx.strokeRect(x, y, r - x, b - y)
  return thumb
}

const prefix = { detector: 'AI', manual: 'T', illustration: 'M' }
export const badge = (source, index) => prefix[source] + number(index)

function frame(ctx, [x, y, r, b], s, source, index, bright, imageWidth) {
  const w = (r - x) * s,
    h = (b - y) * s
  ctx.save()
  ctx.translate(x * s, y * s)
  ctx.strokeStyle = frameColor[source]
  ctx.shadowColor = '#0009'
  ctx.shadowBlur = 2
  ctx.lineWidth = bright ? 2.8 : 1.8
  ctx.strokeRect(0, 0, w, h)
  ctx.shadowBlur = 0
  ctx.fillStyle = frameColor[source]
  if (index != null) {
    const label = badge(source, index)
    const ty = y * s < 23 ? 0 : -21
    ctx.font = '800 12px Manrope, sans-serif'
    const width = Math.ceil(ctx.measureText(label).width) + 10
    const { a, e } = ctx.getTransform()
    const right = Math.min((imageWidth - x) * s, (ctx.canvas.width - e) / a)
    const tx = Math.max(-x * s, Math.min(0, right - width))
    ctx.fillRect(tx, ty, width, 21)
    ctx.fillStyle = '#171616'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ctx.fillText(label, tx + width / 2, ty + 10.5)
  }
  ctx.restore()
}

function handles(ctx, [l, t, r, b], s) {
  const radius = clamp((Math.min(r - l, b - t) * s) / 6, 2, 4)
  ctx.save()
  ctx.fillStyle = '#fff6ed'
  ctx.strokeStyle = '#4b291b'
  ctx.lineWidth = 1.5
  for (const x of [l, r])
    for (const y of [t, b]) {
      ctx.beginPath()
      ctx.arc(x * s, y * s, radius, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()
    }
  ctx.restore()
}

// All layers use one image-space transform. Export gets a fresh uncropped transform.
export function paint(ctx, study, v, transform, kind = 'screen') {
  const { data, image, all, masks } = study
  const { s, x, y, w, h } = transform
  const photo = kind !== 'segmented'
  const exporting = kind !== 'screen'
  const factor = exporting ? Math.max(0.65, Math.min(data.width, data.height) / 760) : 1
  ctx.save()
  ctx.fillStyle = '#040506'
  ctx.fillRect(0, 0, w, h)
  if (photo) {
    study.tone?.render()
    ctx.save()
    if (v.brightness !== 100 || v.contrast !== 100 || v.invert) {
      ctx.filter =
        'brightness(' +
        v.brightness +
        '%) contrast(' +
        v.contrast +
        '%) invert(' +
        (v.invert ? 1 : 0) +
        ')'
    }
    ctx.drawImage(image, x, y, s * data.width, s * data.height)
    ctx.restore()
  }
  if (!exporting && (v.peek || v.mode === 'original')) {
    ctx.restore()
    return
  }
  if (!exporting && (v.mode === 'compare' || v.reveal != null)) {
    const edge = (v.reveal ?? v.split) * w
    ctx.beginPath()
    if (v.reveal == null) ctx.rect(edge, 0, w - edge, h)
    else ctx.rect(0, 0, edge, h)
    ctx.clip()
  }
  ctx.translate(x, y)
  ctx.beginPath()
  ctx.rect(0, 0, s * data.width, s * data.height)
  ctx.clip()
  const rib = exporting ? null : v.hover || v.selected
  const layer = (v.touring || study.visible?.has(rib)) && masks[ribs.indexOf(rib)]
  if (masks.length && (v.mask || !photo)) {
    ctx.globalAlpha = photo ? (v.opacity / 100) * (layer ? 0.22 : 1) : 1
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(photo && !v.touring ? study.filtered : all, 0, 0, s * data.width, s * data.height)
    if (layer) {
      ctx.globalAlpha = Math.min(1, v.opacity / 48)
      ctx.drawImage(layer.highlight, 0, 0, s * data.width, s * data.height)
    }
  }
  ctx.globalAlpha = 1
  ctx.scale(factor, factor)
  if (photo && v.boxes) {
    const editing =
      !exporting &&
      v.mode === 'overlay' &&
      !v.windowTool &&
      data.boxes[v.selectedBox]?.source === 'manual'
    data.boxes.forEach((box, i) => {
      if (editing && i === v.selectedBox) return
      const active = exporting ? null : (v.hoverBox ?? v.selectedBox)
      const rejected = study.reviews?.[i]?.decision === 'rejected'
      if (rejected && (exporting || active !== i)) return
      ctx.globalAlpha = active != null && active !== i ? 0.52 : 1
      if (rejected) ctx.setLineDash([5, 4])
      frame(ctx, box.xyxy, s / factor, box.source, i, active === i, data.width)
      if (rejected) ctx.setLineDash([])
    })
    if (editing) {
      ctx.globalAlpha = 1
      const rect = v.draft ?? data.boxes[v.selectedBox].xyxy
      frame(ctx, rect, s, 'manual', v.selectedBox, true, data.width)
      handles(ctx, rect, s)
    }
  }
  ctx.globalAlpha = 1
  if (!exporting && v.draw && v.draft) frame(ctx, v.draft, s, 'manual', null, true, data.width)
  if (photo && !v.touring) paintLines(ctx, study, v, s / factor, exporting)
  ctx.restore()
}

export function exportedImage(study, state, kind) {
  const { width: w, height: h, sample, boxes } = study.data
  const fontSize = clamp(Math.round(w / 70), 10, 48)
  const notes = sample ? 'PHIM MẪU  /  KHUNG MINH HỌA' : 'NGHIÊN CỨU  /  KHÔNG DÙNG ĐỂ CHẨN ĐOÁN'
  const c = canvas(w, h),
    ctx = c.getContext('2d')
  paint(ctx, study, state, { x: 0, y: 0, s: 1, w, h }, kind)
  ctx.font = '700 ' + fontSize + 'px Manrope, sans-serif'
  const text =
    kind === 'segmented'
      ? 'SEGMENTATION  /  ' + (sample ? 'PHIM MẪU' : 'NGHIÊN CỨU')
      : notes +
        (state.boxes && boxes.some((b) => b.source === 'manual') ? '  /  CÓ VÙNG TỰ KHOANH' : '')
  ctx.fillStyle = '#080808de'
  ctx.fillRect(
    0,
    h - fontSize * 1.8,
    Math.min(w, ctx.measureText(text).width + fontSize * 1.5),
    fontSize * 1.8,
  )
  ctx.fillStyle = '#fff'
  ctx.fillText(text, fontSize * 0.7, h - fontSize * 0.55, w - fontSize * 1.4)
  return new Promise((resolve, reject) =>
    c.toBlob((blob) => (blob ? resolve(blob) : reject(Error('Không thể xuất ảnh.'))), 'image/png'),
  )
}

// A binary data export has no watermark, thumbnail, display filter or other layer.
export function binaryMask(study, rib) {
  const { data, all, masks } = study
  const bits = masks[ribs.indexOf(rib)].bits
  const c = canvas(data.width, data.height),
    ctx = c.getContext('2d', { alpha: false })
  const buf = ctx.createImageData(c.width, c.height)
  const { x: cols, y: rows } = data.restore
  let i = 0
  for (let y = 0; y < c.height; y++) {
    const row = rows[y] * all.width
    for (let x = 0; x < c.width; x++) {
      const shade = 255 * bits[row + cols[x]]
      buf.data[i++] = shade
      buf.data[i++] = shade
      buf.data[i++] = shade
      buf.data[i++] = 255
    }
  }
  ctx.putImageData(buf, 0, 0)
  return new Promise((resolve, reject) =>
    c.toBlob((blob) => (blob ? resolve(blob) : reject(Error('Không thể xuất mask.'))), 'image/png'),
  )
}

export function defaults() {
  return {
    mode: 'overlay',
    split: 0.5,
    mask: true,
    boxes: true,
    opacity: 40,
    brightness: 100,
    contrast: 100,
    invert: false,
    zoom: 1,
    panX: 0,
    panY: 0,
    selected: null,
    hover: null,
    selectedBox: null,
    line: null,
    lineDraft: null,
    measure: false,
    windowTool: false,
    touring: false,
    hoverBox: null,
    draw: false,
    peek: false,
    draft: null,
    reveal: null,
  }
}

export class Viewport {
  constructor(canvas, state, notify) {
    this.canvas = canvas
    this.ctx = canvas.getContext('2d', { alpha: false })
    this.state = state
    this.notify = notify
    new ResizeObserver(() => this.resize()).observe(canvas)
    this.resize()
  }
  resize() {
    const c = this.canvas
    this.w = c.clientWidth
    this.h = c.clientHeight
    this.dpr = Math.min(devicePixelRatio, 2)
    c.width = Math.round(this.w * this.dpr)
    c.height = Math.round(this.h * this.dpr)
    if (this.study && this.w && this.h)
      this.change(this.state.zoom, this.state.panX, this.state.panY)
    else this.invalidate()
  }
  transform() {
    const { w, h } = this
    const { width, height } = this.study.data
    const { zoom, panX, panY } = this.state
    const s = Math.min(w / width, h / height) * zoom
    return { w, h, s, x: (w - width * s) / 2 + panX * w, y: (h - height * s) / 2 + panY * h }
  }
  point(px, py) {
    const { s, x, y } = this.transform()
    return [(px - x) / s, (py - y) / s]
  }
  invalidate() {
    if (this.pending) return
    this.pending = requestAnimationFrame(() => {
      this.pending = 0
      if (!this.study || !this.w || !this.h) return
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
      paint(this.ctx, this.study, this.state, this.transform())
      this.notify()
    })
  }
  change(zoom, panX, panY) {
    const { w, h } = this
    const { width, height } = this.study.data
    const s = Math.min(w / width, h / height) * zoom
    const dx = Math.max(0, ((s * width) / w - 1) / 2)
    const dy = Math.max(0, ((s * height) / h - 1) / 2)
    Object.assign(this.state, { zoom, panX: clamp(panX, -dx, dx), panY: clamp(panY, -dy, dy) })
    this.invalidate()
  }
  stop() {
    cancelAnimationFrame(this.animation)
    this.state.reveal = null
    this.invalidate()
  }
  moveTo(zoom, px, py, duration = 500) {
    this.stop()
    const { zoom: z, panX: x, panY: y } = this.state
    if (reduced.matches || !duration) {
      this.change(zoom, px, py)
      return
    }
    const start = performance.now()
    const tick = (now) => {
      const t = ease(clamp((now - start) / duration, 0, 1))
      this.change(z + (zoom - z) * t, x + (px - x) * t, y + (py - y) * t)
      if (t < 1) this.animation = requestAnimationFrame(tick)
    }
    this.animation = requestAnimationFrame(tick)
  }
  zoomAt(zoom, x = this.w / 2, y = this.h / 2, duration = 0) {
    const { panX, panY, zoom: z } = this.state
    zoom = clamp(zoom, 1, 8)
    const ratio = zoom / z
    this.moveTo(
      zoom,
      panX * ratio + (x / this.w - 0.5) * (1 - ratio),
      panY * ratio + (y / this.h - 0.5) * (1 - ratio),
      duration,
    )
  }
  target(box, zoom = 2.7) {
    const { width, height } = this.study.data
    const [x, y, r, b] = box.xyxy
    const fit = Math.min(this.w / width, this.h / height)
    zoom = Math.max(
      1,
      Math.min(zoom, (this.w * 0.75) / (fit * (r - x)), (this.h * 0.75) / (fit * (b - y))),
    )
    return [
      zoom,
      (((width - x - r) / 2) * fit * zoom) / this.w,
      (((height - y - b) / 2) * fit * zoom) / this.h,
    ]
  }
  reveal() {
    if (reduced.matches) return
    const start = performance.now()
    const draw = (now) => {
      const t = clamp((now - start) / 1150, 0, 1)
      this.state.reveal = t === 1 ? null : ease(t)
      this.invalidate()
      if (t < 1) this.animation = requestAnimationFrame(draw)
    }
    this.state.reveal = 0
    this.animation = requestAnimationFrame(draw)
  }
}
