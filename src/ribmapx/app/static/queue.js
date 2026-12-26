import { number } from './film.js'

export const SUPPORTED_EXT = ['.dcm', '.dicom', '.png', '.jpg', '.jpeg']
export const MAX_CACHED_STUDIES = 12
const SUPPORTED_MIME = new Set(['image/png', 'image/jpeg', 'application/dicom'])
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

function extensionOf(name = '') {
  const lower = String(name).toLowerCase()
  const idx = lower.lastIndexOf('.')
  return idx >= 0 ? lower.slice(idx) : ''
}

export function isSupportedFile(file, { strictExtension = false } = {}) {
  if (!file) return false
  if (file.handle) return true
  const ext = extensionOf(file.name)
  if (SUPPORTED_EXT.includes(ext)) return true
  if (strictExtension) return false
  if (SUPPORTED_MIME.has(file.type)) return true
  // Single/multi picker allows extensionless DICOM files that the server validates.
  return !ext
}

export function filterBatchFiles(files, { fromFolder = false } = {}) {
  const accepted = []
  let skipped = 0
  for (const file of files || []) {
    if (isSupportedFile(file, { strictExtension: fromFolder })) accepted.push(file)
    else skipped++
  }
  if (accepted.length > 1) {
    accepted.sort((a, b) => collator.compare(a.name || '', b.name || ''))
  }
  return { accepted, skipped }
}

function readEntry(entry) {
  return new Promise((resolve) => {
    if (entry.isFile) {
      entry.file(
        (file) => resolve([file]),
        () => resolve([]),
      )
      return
    }
    if (!entry.isDirectory) {
      resolve([])
      return
    }
    const reader = entry.createReader()
    const collected = []
    const readNext = () => {
      reader.readEntries(
        async (entries) => {
          if (!entries.length) {
            resolve(collected)
            return
          }
          for (const child of entries) {
            collected.push(...(await readEntry(child)))
          }
          readNext()
        },
        () => resolve(collected),
      )
    }
    readNext()
  })
}

export async function extractDroppedFiles(dataTransfer) {
  const items = dataTransfer?.items ? [...dataTransfer.items] : []
  const entries = items
    .filter((item) => item.kind === 'file' && typeof item.webkitGetAsEntry === 'function')
    .map((item) => item.webkitGetAsEntry())
    .filter(Boolean)
  if (!entries.length) {
    const files = [...(dataTransfer?.files || [])]
    return { files, fromFolder: files.length > 1 }
  }
  const hasDir = entries.some((entry) => entry.isDirectory)
  const files = []
  for (const entry of entries) {
    files.push(...(await readEntry(entry)))
  }
  return { files, fromFolder: hasDir || files.length > 1 }
}

export async function createThumbnailFromFile(file) {
  if (!file || file.handle) return null
  const ext = extensionOf(file.name)
  const isRaster =
    ext === '.png' ||
    ext === '.jpg' ||
    ext === '.jpeg' ||
    file.type === 'image/png' ||
    file.type === 'image/jpeg'
  if (!isRaster) return null
  try {
    const bitmap = await createImageBitmap(file)
    try {
      return drawThumb(bitmap)
    } finally {
      bitmap.close?.()
    }
  } catch {
    return null
  }
}

export function createThumbnailFromCanvas(source) {
  if (!source?.width || !source?.height) return null
  try {
    return drawThumb(source)
  } catch {
    return null
  }
}

function drawThumb(source) {
  const tw = 144,
    th = 110
  const c = document.createElement('canvas')
  c.width = tw
  c.height = th
  const ctx = c.getContext('2d')
  ctx.fillStyle = '#0b0c0e'
  ctx.fillRect(0, 0, tw, th)
  const s = Math.min(tw / source.width, th / source.height)
  const w = source.width * s,
    h = source.height * s
  ctx.drawImage(source, (tw - w) / 2, (th - h) / 2, w, h)
  return c.toDataURL('image/jpeg', 0.72)
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return ''
  if (bytes >= 1024 * 1024)
    return (bytes / (1024 * 1024)).toLocaleString('vi-VN', { maximumFractionDigits: 1 }) + ' MB'
  return Math.max(1, Math.round(bytes / 1024)) + ' KB'
}

export function summarizeStudyMeta(study) {
  const d = study.data
  const assignedRibs = [
    ...new Set(
      (d.boxes || [])
        .filter((b) => b.source === 'detector' && b.rib)
        .map((b) => b.rib),
    ),
  ]
  const detectorBoxes = (d.boxes || []).filter((b) => b.source === 'detector')
  const manualCount = (d.boxes || []).filter((b) => b.source === 'manual').length
  let accepted = 0,
    rejected = 0,
    pending = 0
  for (const r of study.reviews || []) {
    if (r.decision === 'accepted') accepted++
    else if (r.decision === 'rejected') rejected++
    else if (r.decision === 'pending') pending++
  }
  const devices = [
    ...new Set(
      [
        d.segmentation === 'ok' || d.detection !== 'ok' ? d.device : null,
        d.detection === 'ok' ? d.detector_device || d.device : null,
      ]
        .filter(Boolean)
        .map((x) => (String(x).toUpperCase().startsWith('CUDA') ? 'GPU' : String(x).toUpperCase())),
    ),
  ]
  return {
    format: d.format || null,
    view: d.view || null,
    width: d.width ?? null,
    height: d.height ?? null,
    ribCount: study.availableCount ?? 0,
    boxCount: detectorBoxes.length,
    manualCount,
    assignedRibs,
    measurementsCount: study.lines?.length ?? 0,
    inferenceMs: Number.isFinite(d.inference_ms) ? d.inference_ms : null,
    segmentation: d.segmentation || null,
    detection: d.detection || null,
    segmentationModel: d.segmentation_model || null,
    detectionModel: d.detection_model || null,
    scoreThreshold: d.score_threshold ?? null,
    devices,
    reviews: { accepted, rejected, pending },
  }
}

export class StudyQueue {
  constructor() {
    this.items = []
    this.nextId = 1
    this.accessTick = 1
    this.activeId = null
  }

  get length() {
    return this.items.length
  }

  get active() {
    return this.items.find((item) => item.id === this.activeId) || null
  }

  get(id) {
    return this.items.find((item) => item.id === id) || null
  }

  indexOf(id) {
    return this.items.findIndex((item) => item.id === id)
  }

  add(file) {
    const id = this.nextId++
    const tag = number(id - 1)
    const item = {
      id,
      label: 'Phim ' + tag,
      filmId: 'film-' + tag,
      file,
      localName: file?.handle ? 'PACS' : file?.name || 'Phim ' + tag,
      sizeBytes: Number.isFinite(file?.size) ? file.size : null,
      status: 'queued',
      error: null,
      thumbUrl: null,
      study: null,
      edits: null,
      viewState: null,
      meta: null,
      lastAccess: ++this.accessTick,
    }
    this.items.push(item)
    return item
  }

  touch(item) {
    if (item) item.lastAccess = ++this.accessTick
  }

  remove(id) {
    const idx = this.indexOf(id)
    if (idx === -1) return null
    const [removed] = this.items.splice(idx, 1)
    removed.study = null
    removed.edits = null
    removed.viewState = null
    if (this.activeId === id) {
      const fallback = this.items[Math.min(idx, this.items.length - 1)]
      this.activeId = fallback?.id ?? null
    }
    return removed
  }

  clear() {
    this.items = []
    this.activeId = null
    this.nextId = 1
  }

  evictOverflow() {
    const cached = this.items.filter(
      (item) =>
        item.study &&
        item.id !== this.activeId &&
        !item.edits?.dirty,
    )
    const totalCached = this.items.filter((item) => item.study).length
    if (totalCached <= MAX_CACHED_STUDIES) return 0
    cached.sort((a, b) => a.lastAccess - b.lastAccess)
    let evicted = 0
    let remaining = totalCached
    for (const item of cached) {
      if (remaining <= MAX_CACHED_STUDIES) break
      item.meta = summarizeStudyMeta(item.study)
      item.study = null
      item.edits = null
      item.status = 'queued'
      remaining--
      evicted++
    }
    return evicted
  }

  filtered(filter = 'all', query = '', { hideNames = false } = {}) {
    const needle = String(query || '').trim().toLowerCase()
    return this.items.filter((item) => {
      if (filter === 'flagged' && !(item.meta?.boxCount > 0)) return false
      if (filter === 'queued' && item.status !== 'queued') return false
      if (filter === 'error' && item.status !== 'error') return false
      if (!needle) return true
      const hay = [
        item.label,
        item.filmId,
        hideNames ? '' : item.localName,
        item.meta?.format || '',
        item.meta?.view || '',
        ...(item.meta?.assignedRibs || []),
      ]
        .join(' ')
        .toLowerCase()
      return hay.includes(needle)
    })
  }

  stats() {
    let ready = 0,
      queued = 0,
      error = 0,
      flagged = 0
    for (const item of this.items) {
      if (item.status === 'ready') ready++
      else if (item.status === 'error') error++
      else if (item.status === 'queued') queued++
      if (item.meta?.boxCount > 0) flagged++
    }
    return { total: this.items.length, ready, queued, error, flagged }
  }
}

export function buildBatchJson(items) {
  const films = items.map((item) => {
    const meta = item.study ? summarizeStudyMeta(item.study) : item.meta
    return {
      film_id: item.filmId,
      status: item.status,
      error: item.status === 'error' ? item.error : null,
      format: meta?.format ?? null,
      view: meta?.view ?? null,
      width: meta?.width ?? null,
      height: meta?.height ?? null,
      segmentation: meta?.segmentation ?? null,
      detection: meta?.detection ?? null,
      segmentation_model: meta?.segmentationModel ?? null,
      detection_model: meta?.detectionModel ?? null,
      score_threshold: meta?.scoreThreshold ?? null,
      inference_ms: meta?.inferenceMs ?? null,
      ribs_segmented: meta?.ribCount ?? null,
      regions_total: meta?.boxCount ?? null,
      assigned_ribs: meta?.assignedRibs ?? [],
      reviews_summary: meta?.reviews ?? null,
      manual_regions: meta?.manualCount ?? 0,
      measurements_count: meta?.measurementsCount ?? 0,
    }
  })
  return {
    schema: 'ribmapx-batch-summary/v1',
    usage: 'research only',
    note: 'Local filenames are intentionally excluded for privacy.',
    count: films.length,
    analyzed_count: films.filter((f) => f.status === 'ready').length,
    films,
  }
}

function csvCell(value) {
  const s = value == null ? '' : String(value)
  if (/[",\r\n]/.test(s)) return '"' + s.replaceAll('"', '""') + '"'
  return s
}

export function buildBatchCsv(items) {
  const summary = buildBatchJson(items)
  const header = [
    'film_id',
    'status',
    'format',
    'view',
    'width',
    'height',
    'segmentation',
    'detection',
    'segmentation_model',
    'detection_model',
    'score_threshold',
    'inference_ms',
    'ribs_segmented',
    'regions_total',
    'assigned_ribs',
    'reviews_accepted',
    'reviews_rejected',
    'reviews_pending',
    'manual_regions',
    'measurements_count',
    'error',
  ]
  const rows = [header.join(',')]
  for (const f of summary.films) {
    rows.push(
      [
        f.film_id,
        f.status,
        f.format,
        f.view,
        f.width,
        f.height,
        f.segmentation,
        f.detection,
        f.segmentation_model,
        f.detection_model,
        f.score_threshold,
        f.inference_ms,
        f.ribs_segmented,
        f.regions_total,
        (f.assigned_ribs || []).join(';'),
        f.reviews_summary?.accepted ?? '',
        f.reviews_summary?.rejected ?? '',
        f.reviews_summary?.pending ?? '',
        f.manual_regions,
        f.measurements_count,
        f.error,
      ]
        .map(csvCell)
        .join(','),
    )
  }
  return '\uFEFF' + rows.join('\n') + '\n'
}
