import { makeAtlas, ribs } from './atlas.js'
import {
  $,
  number,
  clamp,
  defaults,
  Viewport,
  decodeStudy,
  exportedImage,
  binaryMask,
  ribAt,
  thumbnail,
  frameColor,
  badge,
} from './film.js'
import { makeTour } from './motion.js'
import { BoxHistory, handleAt, adjustBox } from './annotations.js'

import { comparison } from './comparison.js'
import { library, requestFilm } from './library.js'
import { toneControls } from './tone.js'
import { startWindow } from './windowing.js'
import { calibrated, lineHit, reading } from './measurement.js'
import { decisions, summary, renderNotes, toggleDraft, printDraft } from './reports.js'
import { evidence, sourceName } from './findings.js'
import { maskControls } from './layers.js'

const v = defaults()
let status,
  study,
  busy = false,
  edits,
  openPending,
  noticeTimer,
  sequence = 0
const view = new Viewport($('film'), v, () => {
  $('scale').textContent = Math.round(v.zoom * 100) + '%'
  $('sides').hidden = !study?.data.sample || v.zoom > 1.001 || pair.active()
  pair.track()
  levels.labels()
  $('tune').classList.toggle(
    'active',
    v.windowTool ||
      v.invert ||
      v.brightness !== 100 ||
      v.contrast !== 100 ||
      !!(study?.tone && study.tone.setting !== study.tone.options[0]),
  )
  $('minus').disabled = busy || v.zoom <= 1
  $('plus').disabled = busy || v.zoom >= 8
  // Keep touch controls clear of a box at the lower edge, including after a zoom.
  const rect =
    v.lineDraft ?? study?.lines[v.line] ?? v.draft ?? study?.data.boxes[v.selectedBox]?.xyxy
  const { y, s, h } = view.transform()
  const bottom = corner ? y + s * corner[1] : rect ? y + s * rect[3] : 0
  $('stage').classList.toggle('controls-above', bottom >= h - 74)
})
const pair = comparison(
  view,
  () => canInteract(),
  () => levels.labels(),
)
const levels = toneControls(view, pair, toggleWindow, notice)
const atlas = makeAtlas(hoverRib, selectRib)
const layers = maskControls(() => {
  showLayers()
  v.mask = study.visible.size > 0
  if (v.mask) v.opacity ||= 40
  if (v.selected && !study.visible.has(v.selected) && v.selectedBox == null) resetSelection(false)
  sync()
})
const tour = makeTour(view, atlas, sync)
const sheet = $('sheet')
function setupPanelSize() {
  const handle = $('resize-panel')
  const panel = $('results-panel')
  const main = panel.parentElement
  let desired
  const maxWidth = () => Math.max(326, Math.min(620, main.clientWidth - 750))
  function resize() {
    if (desired == null || main.clientWidth < 1120) main.style.removeProperty('--rail')
    else main.style.setProperty('--rail', clamp(desired, 326, maxWidth()) + 'px')
    const current = panel.offsetWidth
    handle.setAttribute('aria-valuemin', '326')
    handle.setAttribute('aria-valuemax', String(maxWidth()))
    handle.setAttribute('aria-valuenow', String(clamp(current, 326, maxWidth())))
  }
  handle.onpointerdown = (e) => {
    if (e.button !== 0) return
    handle.setPointerCapture(e.pointerId)
  }
  handle.onpointermove = (e) => {
    if (!handle.hasPointerCapture(e.pointerId)) return
    desired = main.getBoundingClientRect().right - e.clientX
    resize()
  }
  handle.ondblclick = () => {
    desired = null
    resize()
  }
  handle.onkeydown = (e) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Enter'].includes(e.key)) return
    e.preventDefault()
    if (e.key === 'Home') desired = 326
    else if (e.key === 'End') desired = maxWidth()
    else if (e.key === 'Enter') desired = null
    else desired = panel.offsetWidth + (e.key === 'ArrowLeft' ? 24 : -24)
    resize()
  }
  window.addEventListener('resize', resize)
  resize()
}
setupPanelSize()
for (const [menu, anchor] of [
  ['tool-menu', 'more-tools'],
  ['adjust', 'tune'],
]) {
  const el = $(menu)
  function position() {
    if (!el.matches(':popover-open')) return
    const r = $(anchor).getBoundingClientRect()
    const left = clamp(
      (r.left + r.right - el.offsetWidth) / 2,
      8,
      window.innerWidth - el.offsetWidth - 8,
    )
    el.style.left = left + 'px'
    el.style.top =
      clamp(r.top - el.offsetHeight - 10, 8, window.innerHeight - el.offsetHeight - 8) + 'px'
  }
  el.addEventListener('beforetoggle', () => requestAnimationFrame(position))
  new ResizeObserver(position).observe(el)
  window.addEventListener('resize', position)
}
const modes = [...document.querySelectorAll('[data-mode]')]
const split = $('split').querySelector('input')
const side = (r) => (r?.startsWith('R') ? 'phải' : 'trái')
const label = (r) => (r ? 'Xương sườn ' + r.slice(1) + ' bên ' + side(r) : 'Chưa xác định xương')
const canInteract = () => !!study && !busy && !sheet.open
const marking = () => v.measure || v.draw
const lineSelected = () => v.line != null && v.mode === 'overlay' && !v.peek && !tour.active()
const reviewable = () =>
  v.selectedBox != null &&
  study?.reviews[v.selectedBox]?.decision &&
  v.mode === 'overlay' &&
  !v.peek &&
  !tour.active() &&
  !v.windowTool
const editable = () =>
  v.mode === 'overlay' &&
  v.boxes &&
  !v.peek &&
  !marking() &&
  !v.windowTool &&
  !tour.active() &&
  study?.data.boxes[v.selectedBox]?.source === 'manual'
const pressed = (el, yes) => el.setAttribute('aria-pressed', String(yes))

function dismissNotice() {
  clearTimeout(noticeTimer)
  $('toast').hidden = true
  $('undo').onclick = null
}
function notice(message, undo) {
  dismissNotice()
  $('toast').querySelector('span').textContent = message
  $('undo').hidden = !undo
  $('undo').onclick = undo || null
  $('toast').hidden = false
  noticeTimer = setTimeout(dismissNotice, undo ? 9000 : 6200)
}

function dialog(id, title) {
  tour.stop()
  $('sheet-title').textContent = title
  for (const panel of sheet.querySelectorAll('section')) panel.hidden = panel.id !== id
  sheet.showModal()
}
sheet.addEventListener('click', (e) => {
  if (e.target !== sheet) return
  const r = sheet.getBoundingClientRect()
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
    sheet.close()
})
sheet.onclose = () => {
  if (!sheet.open) openPending = null
}
$('guide').onclick = () => dialog('help', 'Hướng dẫn đọc phim')
$('source').onclick = $('detail').onclick = () => {
  $('description').textContent = study?.data.sample
    ? 'Phim mẫu công khai. Hai khung màu tím do nhóm đặt để minh họa, không phải kết quả phát hiện gãy xương.'
    : 'Chỉ mở phim ngực thẳng đã được phép sử dụng. Phiên làm việc sẽ kết thúc khi đóng trang.'
  const list = $('technical')
  list.replaceChildren()
  const { seg, segmenter, detector, digest, devices } = modelInfo(study?.data)
  const info = [
    ['PACS', status?.pacs ? 'DICOMweb · Chỉ đọc' : 'Chưa cấu hình'],
    ['Phân đoạn', seg?.run || segmenter || 'Chưa kết nối'],
    [
      'Phát hiện gãy',
      detector ? [detector, digest?.slice(0, 10)].filter(Boolean).join(' · ') : 'Chưa kết nối',
    ],
    ['Xử lý', 'Cục bộ · ' + (devices.join(' · ') || '—')],
  ]
  if (study)
    info.unshift(['Định dạng', study.data.format + ' · ' + (study.data.view || 'Chưa rõ tư thế')])
  if (study?.data.score_threshold != null)
    info.push(['Ngưỡng phát hiện', study.data.score_threshold.toFixed(5)])
  if (study) info.push(['Mask xuất', 'Ngưỡng trước, khôi phục bằng điểm gần nhất'],
    ['Mask liên kết', 'Nội suy xác suất trước khi lấy ngưỡng'])
  if (seg?.sha256) info.push(['SHA-256 · ' + segmenter, seg.sha256.slice(0, 12) + '…'])
  for (const [key, value] of info) {
    const dt = document.createElement('dt'),
      dd = document.createElement('dd')
    dt.textContent = key
    dd.textContent = value
    list.append(dt, dd)
  }
  dialog('about', 'Thông tin phiên đọc')
}

function modelInfo(d = {}) {
  const segmenter = d.segmentation_model || d.segmenter?.name || status?.segmentation?.name
  const meta = d.segmenter ?? status?.segmentation
  const seg = meta?.name === segmenter ? meta : null
  const detector = d.detection_model || status?.detection_model || (status?.detector ? 'ONNX' : null)
  const digest = d.detector_sha256 || (detector ? status?.detector : null)
  const device = d.device || status?.device
  const devices = new Set()
  function addDevice(value) {
    if (!value) return
    const name = String(value).toUpperCase()
    devices.add(name.startsWith('CUDA') ? 'GPU' : name)
  }
  if (d.segmentation === 'ok' || d.detection !== 'ok') addDevice(device)
  if (d.detection === 'ok') addDevice(d.detector_device || device)
  return { seg, segmenter, detector, digest, devices: [...devices] }
}

function inferenceInfo(d) {
  if (d.segmentation !== 'ok' && d.detection !== 'ok') return ''
  const { segmenter, detector, devices } = modelInfo(d)
  const parts = []
  if (d.segmentation === 'ok' && segmenter) parts.push(segmenter.replace(/^SEG-/, ''))
  if (d.detection === 'ok' && detector)
    parts.push(detector.replace(/^DET-/, '').replace(/^F1-PROJECTED$/, 'F1'))
  parts.push(...devices)
  if (Number.isFinite(d.inference_ms) && d.inference_ms >= 0) {
    const ms = d.inference_ms
    parts.push(
      ms >= 1000
        ? (ms / 1000).toLocaleString('vi-VN', { maximumFractionDigits: 2 }) + ' s'
        : ms < 1
          ? '<1 ms'
          : Math.round(ms) + ' ms',
    )
  }
  return parts.join(' · ')
}

function reviewProgress() {
  let total = 0,
    done = 0
  for (const { decision } of study.reviews) {
    if (!decision) continue
    total++
    if (decision !== 'pending') done++
  }
  $('count').hidden = !total
  if (total) {
    $('ratio').textContent = done + '/' + total
    $('count').setAttribute('aria-label', `Đã duyệt ${done} trên ${total} vùng`)
  }
}

function refreshResults() {
  const d = study.data
  renderNotes(study)
  const boxes = d.boxes
  $('results').replaceChildren()
  reviewProgress()
  $('det-note').textContent = {
    illustration: 'Khung minh họa trên phim mẫu.',
    ok: boxes.some((b) => b.source === 'detector')
      ? 'Đối chiếu từng vùng với ảnh gốc.'
      : 'Mô hình không đánh dấu vùng nào. Không loại trừ gãy xương.',
    unavailable: 'Chưa kết nối mô hình phát hiện gãy.',
    failed: 'Không chạy được mô hình phát hiện gãy. Kiểm tra máy chủ.',
  }[d.detection]
  const memoryFailure = (code) => ['cuda_oom', 'out_of_memory'].includes(code)
  if (memoryFailure(d.det_error_code))
    $('det-note').textContent = 'Thiếu bộ nhớ khi phát hiện gãy. Thử ảnh nhỏ hơn hoặc dùng CPU.'
  $('seg-note').hidden = d.segmentation === 'ok'
  $('seg-note').textContent =
    d.segmentation === 'failed'
      ? 'Phân đoạn không thành công. Kiểm tra mô hình.'
      : 'Chưa kết nối mô hình phân đoạn.'
  if (memoryFailure(d.seg_error_code))
    $('seg-note').textContent = 'Thiếu bộ nhớ khi phân đoạn. Chưa thể gán số sườn.'
  $('show-mask').disabled = $('opacity').disabled = !study.availableCount
  $('show-box').disabled = !boxes.length
  $('add-box').hidden = !!boxes.length
  $('play').hidden = !d.sample || !study.availableCount || boxes[1]?.source !== 'illustration'
  const available = study.masks.map((m) => m.count > 0)
  if (d.masks.length && available.some((x) => !x)) {
    $('seg-note').textContent = study.availableCount
      ? 'Số mờ chỉ kênh không có vùng phân đoạn.'
      : 'Mô hình không trả về vùng phân đoạn nào.'
    $('seg-note').hidden = false
  }
  atlas.refresh(
    boxes.filter((_, i) => study.reviews[i].decision !== 'rejected'),
    available,
    study !== lastStudy,
  )
  lastStudy = study
  boxes.forEach((box, i) => {
    const row = document.createElement('li')
    const b = document.createElement('button')
    b.className = 'hit'
    b.innerHTML =
      '<span class="thumb"><small></small></span><span><b></b><em></em></span><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 16 16 4 M5 4H16V15"/></svg>'
    b.style.setProperty('--frame-color', frameColor[box.source])
    b.querySelector('.thumb').prepend(thumbnail(study, box))
    b.querySelector('small').textContent = badge(box.source, i)
    b.querySelector('b').textContent = label(box.rib)
    b.querySelector('em').textContent = (box.rib ? box.rib + ' · ' : '') + sourceName[box.source]
    if (box.source === 'detector') {
      const detail = document.createElement('span')
      detail.className = 'evidence'
      detail.textContent = evidence(box)
      b.toggleAttribute('data-uncertain', !box.rib)
      b.querySelector('em').after(detail)
    }
    const decision = study.reviews[i].decision
    if (decision && (decision !== 'pending' || box.source === 'detector')) {
      b.querySelector('em').textContent += ' · ' + decisions[decision]
      b.dataset.review = decision
    }
    b.onclick = () => selectBox(i)
    b.onpointerenter = () => hoverBox(i)
    b.onpointerleave = () => hoverBox(null)
    b.onfocus = () => hoverBox(i)
    b.onblur = () => hoverBox(null)
    row.append(b)
    if (box.source === 'manual') {
      const remove = document.createElement('button')
      remove.textContent = '×'
      remove.className = 'delete'
      remove.setAttribute('aria-label', 'Xóa vùng ' + number(i))
      remove.title = 'Xóa vùng ' + number(i)
      remove.onclick = () => removeBox(i)
      row.append(remove)
    }
    $('results').append(row)
  })
}

function sync() {
  if (!study) return
  pair.update()
  const tool = v.peek ? 'original' : pair.active() ? 'compare' : v.mode
  const overlay = tool !== 'original'
  for (const b of modes) pressed(b, b.dataset.mode === tool)
  $('show-mask').checked = v.mask && overlay
  $('show-box').checked = v.boxes && overlay
  for (const key of ['opacity']) {
    const el = $(key)
    el.value = v[key]
    el.style.setProperty('--value', (100 * (el.value - el.min)) / (el.max - el.min) + '%')
    el.nextElementSibling.value = v[key] + '%'
  }
  $('split').hidden = tool !== 'compare' || pair.active()
  split.value = Math.round(v.split * 100)
  $('split').style.left = v.split * 100 + '%'
  $('film').dataset.cursor = marking() ? 'draw' : v.windowTool && study.tone ? 'window' : ''
  pressed($('draw'), marking())
  $('draw').classList.toggle('measuring', v.measure)
  $('draw').querySelector('span').textContent = v.measure ? 'Đo khoảng cách' : 'Khoanh vùng'
  $('draw').setAttribute('aria-label', v.measure ? 'Đo khoảng cách' : 'Khoanh vùng')
  $('hint').hidden = (!marking() && !v.windowTool) || v.peek
  if (!marking()) {
    corner = keyPoint = null
    $('cross').hidden = true
  }
  if (!$('hint').hidden) {
    $('draw-hint').textContent = v.windowTool
      ? 'Kéo ngang chỉnh W, dọc chỉnh L'
      : corner
        ? v.measure
          ? 'Chọn điểm cuối'
          : 'Chọn góc đối diện'
        : v.measure
          ? 'Kéo hoặc chọn hai điểm để đo'
          : 'Kéo trên phim hoặc chọn hai góc'
    $('cancel-draw').firstChild.textContent = v.windowTool ? 'Xong' : 'Hủy'
  }
  $('selection').hidden =
    !overlay ||
    marking() ||
    v.windowTool ||
    tour.active() ||
    (!v.selected && v.selectedBox == null && v.line == null)
  const box = study.data.boxes[v.selectedBox]
  $('selection-label').textContent = lineSelected()
    ? reading(study.lines[v.line], study.calibration)
    : box
      ? ['Vùng ' + number(v.selectedBox), box.rib || 'Chưa xác định', sourceName[box.source]].join(
          ' · ',
        )
      : label(v.selected)
  $('verdict').hidden = !reviewable()
  pressed($('accept'), study.reviews[v.selectedBox]?.decision === 'accepted')
  pressed($('reject'), study.reviews[v.selectedBox]?.decision === 'rejected')
  $('remove-box').hidden = $('edit-hint').hidden = !editable()
  $('remove-line').hidden = $('calibrate').hidden = !lineSelected()
  $('history').hidden = tour.active() || (!edits.past.length && !edits.future.length)
  $('undo-edit').disabled = busy || !edits.past.length
  $('redo-edit').disabled = busy || !edits.future.length
  $('metadata').hidden = tour.active()
  focus()
}
function focus() {
  const rib = v.hover || v.selected
  atlas.focus(rib, v.selected)
  const active = v.hoverBox ?? v.selectedBox
  $('results')
    .querySelectorAll('.hit')
    .forEach((b, i) => {
      b.classList.toggle('active', i === active)
      b.classList.toggle('related', !!rib && active == null && study.data.boxes[i].rib === rib)
      pressed(b, i === v.selectedBox)
    })
  view.invalidate()
}

function hoverRib(rib) {
  if (!study || tour.active() || marking() || v.windowTool) return
  if (rib && !study.masks[ribs.indexOf(rib)]?.count) return
  if (v.hover === rib && v.hoverBox === null) return
  v.hover = rib
  v.hoverBox = null
  focus()
}
function hoverBox(i) {
  if (!study || tour.active() || marking() || v.windowTool || v.hoverBox === i) return
  v.hoverBox = i
  v.hover = i == null ? null : study.data.boxes[i]?.rib
  focus()
}
function resetSelection(home = true) {
  clearPointer()
  Object.assign(v, {
    hover: null,
    hoverBox: null,
    selected: null,
    selectedBox: null,
    line: null,
    measure: false,
    lineDraft: null,
    windowTool: false,
    draft: null,
    draw: false,
  })
  if (home) view.moveTo(1, 0, 0)
}
function showLayers() {
  if (v.mode === 'original') v.mode = 'overlay'
  v.peek = false
}
function selectRib(rib) {
  if (!canInteract() || !study.masks[ribs.indexOf(rib)]?.count) return
  dismissNotice()
  const keep = v.selected !== rib || v.selectedBox != null
  showLayers()
  resetSelection(v.selectedBox != null)
  v.selected = keep ? rib : null
  layers.reveal(rib)
  v.mask = true
  v.opacity ||= 40
  sync()
}
function selectBox(i, fromFilm = false) {
  if (!canInteract()) return
  dismissNotice()
  const box = study.data.boxes[i]
  const inPlace = fromFilm && box.source === 'manual'
  const same = i === v.selectedBox && !inPlace && (box.source !== 'manual' || v.zoom > 1)
  v.mode = 'overlay'
  resetSelection(same)
  if (!same) {
    v.boxes = true
    v.selected = box.rib
    v.selectedBox = i
    if (!inPlace) view.moveTo(...view.target(box), 700)
    if (fromFilm && matchMedia('(min-width:901px)').matches)
      $('results').children[i].scrollIntoView({ block: 'nearest' })
    if (!fromFilm && matchMedia('(max-width:900px)').matches)
      document.querySelector('.reader').scrollIntoView({ block: 'nearest' })
  }
  sync()
}
$('clear-selection').onclick = () => {
  resetSelection(!editable() && !lineSelected())
  film.focus({ preventScroll: true })
  sync()
}

function setMode(mode) {
  if (!canInteract()) return
  view.stop()
  if (mode !== 'overlay') v.line = null
  if (mode === 'paired') resetSelection(false)
  v.mode = mode
  v.peek = false
  clearPointer()
  v.draw = v.measure = v.windowTool = false
  if (mode !== 'original' && !v.mask && !v.boxes) {
    v.mask = study.visible.size > 0
    v.boxes = !!study.data.boxes.length
  }
  if (mode === 'compare') v.split = 0.5
  sync()
}
for (const b of modes) b.onclick = () => setMode(b.dataset.mode)
function positionSplit(e) {
  const r = $('stage').getBoundingClientRect()
  v.split = clamp((e.clientX - r.left) / r.width, 0.04, 0.96)
  sync()
}
split.onpointerdown = (e) => {
  e.preventDefault()
  split.setPointerCapture(e.pointerId)
  positionSplit(e)
}
split.onpointermove = (e) => {
  if (split.hasPointerCapture(e.pointerId)) {
    e.preventDefault()
    positionSplit(e)
  }
}
split.oninput = () => {
  v.split = clamp(split.value / 100, 0.04, 0.96)
  sync()
}
for (const [id, key] of [
  ['show-mask', 'mask'],
  ['show-box', 'boxes'],
]) {
  $(id).onchange = (e) => {
    if (v.mode === 'original') {
      v.boxes = false
      v.mask = false
    }
    showLayers()
    v[key] = e.target.checked
    if (key === 'mask' && v.mask) {
      if (!study.visible.size) layers.restore()
      v.opacity ||= 40
    }
    if (!v[key]) resetSelection(false)
    sync()
  }
}
$('opacity').oninput = (e) => {
  v.opacity = Number(e.target.value)
  if (v.opacity && !study.visible.size) layers.restore()
  v.mask = study.visible.size > 0
  if (!v.opacity) {
    clearTimeout(hoverTimer)
    v.hover = null
  }
  showLayers()
  sync()
}
$('reset').onclick = () => {
  levels.reset()
  pair.reset()
  resetSelection()
  Object.assign(v, { brightness: 100, contrast: 100, invert: false, split: 0.5 })
  sync()
}
$('scale').onclick = () => {
  resetSelection()
  sync()
}
$('minus').onclick = () => view.zoomAt(v.zoom / 1.3, undefined, undefined, 215)
$('plus').onclick = () => view.zoomAt(v.zoom * 1.3, undefined, undefined, 215)
$('expand').onclick = () => {
  const active = document.body.classList.toggle('focus')
  pressed($('expand'), active)
  $('expand').title = active ? 'Hiện bảng kết quả (F)' : 'Xem phim toàn khung (F)'
  $('expand').setAttribute('aria-label', $('expand').title)
  requestAnimationFrame(() => view.change(v.zoom, v.panX, v.panY))
  window.scrollTo(0, 0)
}
function toggleDraw(measure = false) {
  if (!canInteract()) return
  dismissNotice()
  view.stop()
  const next = !(measure ? v.measure : v.draw)
  resetSelection(false)
  v.measure = next && measure
  v.draw = next && !measure
  v.boxes = true
  v.mode = 'overlay'
  $('film').focus()
  sync()
}
$('draw').onclick = () => toggleDraw(v.measure)
$('add-box').onclick = () => toggleDraw()
$('use-box').onclick = () => {
  $('tool-menu').hidePopover()
  toggleDraw()
}
$('use-line').onclick = () => {
  $('tool-menu').hidePopover()
  toggleDraw(true)
}
$('tool-menu').onbeforetoggle = (e) => {
  if (e.newState !== 'open') return
  const menu = $('measurements')
  menu.replaceChildren()
  if (study.lines.length)
    menu.append(document.createTextNode(study.calibration?.source || 'Chưa hiệu chuẩn'))
  study.lines.forEach((line, i) => {
    const el = document.createElement('button')
    el.textContent = 'Đo ' + number(i) + ' · ' + reading(line, study.calibration)
    el.onclick = () => {
      $('tool-menu').hidePopover()
      selectLine(i)
      const [x, y, r, b] = line
      view.moveTo(
        ...view.target({ xyxy: [Math.min(x, r), Math.min(y, b), Math.max(x, r), Math.max(y, b)] }),
      )
    }
    menu.append(el)
  })
}
function toggleWindow() {
  if (!study.tone && !(pair.active() && pair.prior.study.tone))
    return notice('Window/Level chỉ áp dụng cho phim DICOM.')
  const next = !v.windowTool
  resetSelection(false)
  v.windowTool = next
  film.focus({ preventScroll: true })
  sync()
}

function boxFrom(a, b) {
  const { width, height } = study.data
  const x1 = clamp(Math.round(Math.min(a[0], b[0])), 0, width)
  const x2 = clamp(Math.round(Math.max(a[0], b[0])), 0, width)
  const y1 = clamp(Math.round(Math.min(a[1], b[1])), 0, height)
  const y2 = clamp(Math.round(Math.max(a[1], b[1])), 0, height)
  return [x1, y1, x2, y2]
}
function onImage([x, y]) {
  return x >= 0 && y >= 0 && x < study.data.width && y < study.data.height
}
function pointInFilm([x, y]) {
  return [
    clamp(Math.floor(x), 0, study.data.width - 1) + 0.5,
    clamp(Math.floor(y), 0, study.data.height - 1) + 0.5,
  ]
}
function draftShape(a, b) {
  if (v.measure) v.lineDraft = [...pointInFilm(a), ...pointInFilm(b)]
  else v.draft = boxFrom(a, b)
}
function commitShape(a, b) {
  const line = v.measure
  clearPointer()
  if (!line) return commitBox(boxFrom(a, b))
  if (!onImage(a) || !onImage(b)) {
    sync()
    return notice('Chọn cả hai điểm bên trong phim.')
  }
  const rect = [...pointInFilm(a), ...pointInFilm(b)]
  const i = study.lines.length
  if (i >= 100 || !validLine(rect)) {
    sync()
    return notice(
      i >= 100 ? 'Tối đa 100 phép đo trên một phim.' : 'Chọn hai điểm khác nhau trên phim.',
    )
  }
  edits.measure(i, rect)
  selectLine(i)
}
const validLine = ([x, y, r, b]) => x !== r || y !== b
function selectLine(i) {
  updatedBoxes(null)
  v.mode = 'overlay'
  v.line = i
  sync()
}
function removeLine() {
  if (!lineSelected()) return
  edits.measure(v.line, null)
  updatedBoxes(null)
  notice('Đã xóa phép đo', () => stepHistory(false))
}
$('remove-line').onclick = removeLine
$('calibrate').onclick = () => {
  const cal = study.calibration
  const pitch = cal?.pitch
  $('calibration-source').textContent = cal
    ? 'Nguồn ' +
      (cal.source === 'MANUAL' ? 'vật chuẩn do bạn chọn' : cal.source) +
      ' · Hàng × cột ' +
      pitch.map((n) => Number(n.toPrecision(6))).join(' × ') +
      ' mm. Kiểm tra mặt phẳng hiệu chuẩn.'
    : 'Chưa có hiệu chuẩn đáng tin cậy. Đang đo bằng pixel. ' +
      (study.spacing?.pitch
        ? 'Giữ tỷ lệ pixel trong DICOM.'
        : 'Hiệu chuẩn thủ công giả định pixel vuông.')
  $('known-length').value = ''
  $('revert-calibration').hidden = cal?.source !== 'MANUAL'
  dialog('calibration', 'Hiệu chuẩn thước đo')
  $('known-length').focus()
}
function changeCalibration(value) {
  const i = v.line
  edits.calibrate(value, i)
  sheet.close()
  selectLine(i)
}
$('calibration-form').onsubmit = (e) => {
  e.preventDefault()
  if (!lineSelected() || !e.target.reportValidity()) return
  changeCalibration(calibrated(study, study.lines[v.line], $('known-length').valueAsNumber))
}
$('revert-calibration').onclick = () =>
  changeCalibration(study.spacing?.source ? study.spacing : null)

function decide(answer, advance = false) {
  if (!canInteract() || !reviewable()) return
  const i = v.selectedBox
  if (!advance || study.reviews[i].decision !== answer) {
    if (edits.decide(i, answer)) updatedBoxes(i)
  }
  if (advance) {
    for (let offset = 1; offset < study.reviews.length; offset++) {
      const index = (i + offset) % study.reviews.length
      if (study.reviews[index].decision === 'pending') return selectBox(index)
    }
    notice('Đã duyệt hết các gợi ý trên phim.')
  }
}
$('accept').onclick = (e) => decide('accepted', e.shiftKey)
$('reject').onclick = (e) => decide('rejected', e.shiftKey)

function commitBox(rect) {
  const [x, y, r, b] = rect
  if (r - x < 2 || b - y < 2) {
    sync()
    notice('Vùng quá nhỏ. Chọn lại hai góc trên phim.')
    return
  }
  if (study.data.boxes.length >= 100) {
    notice('Tối đa 100 vùng trên mỗi phim.')
    return
  }
  const i = study.data.boxes.length
  if (edits.edit(i, rect)) updatedBoxes(i)
}

function updatedBoxes(i) {
  dismissNotice()
  view.stop()
  resetSelection(false)
  if (i != null) {
    v.mode = 'overlay'
    v.boxes = true
    v.selectedBox = i
    v.selected = study.data.boxes[i].rib
  }
  refreshResults()
  sync()
  film.focus({ preventScroll: true })
}
function removeBox(i) {
  if (!canInteract() || tour.active() || !edits.edit(i, null)) return
  updatedBoxes(null)
  notice('Đã xóa vùng ' + number(i), () => stepHistory(false))
}
function stepHistory(redo) {
  if (!canInteract() || tour.active()) return
  if (corner || drag?.handle || drag?.lineEnd != null || (marking() && drag)) {
    if (!redo) cancelDraft()
    return
  }
  const change = edits.step(redo)
  if (!change) return
  if (change.index != null && ['calibration', 'line'].includes(change.kind))
    selectLine(change.index)
  else updatedBoxes(change.index)
}
function cancelDraft() {
  clearPointer()
  v.draw = v.measure = v.windowTool = false
  film.focus({ preventScroll: true })
  sync()
}
$('cancel-draw').onclick = cancelDraft
$('undo-edit').onclick = () => stepHistory(false)
$('redo-edit').onclick = () => stepHistory(true)
$('remove-box').onclick = () => {
  if (editable()) removeBox(v.selectedBox)
}

const film = $('film'),
  pointers = new Map()
let drag, pinch, corner, keyPoint, hoverTimer, lastStudy
function coordinates(e) {
  const r = film.getBoundingClientRect()
  return [e.clientX - r.left, e.clientY - r.top]
}
function hitBox(p) {
  if (
    !v.boxes ||
    v.mode === 'original' ||
    v.peek ||
    (v.mode === 'compare' && p[0] < v.split * view.w)
  )
    return null
  const [x, y] = view.point(...p)
  const i = study.data.boxes.findLastIndex(
    ({ xyxy: [x1, y1, x2, y2] }, index) =>
      (study.reviews[index].decision !== 'rejected' || index === v.selectedBox) &&
      x1 <= x &&
      x <= x2 &&
      y1 <= y &&
      y <= y2,
  )
  return i === -1 ? null : i
}
function findLine(p, touch = false) {
  if (v.mode !== 'overlay' || v.peek || v.windowTool) return null
  return lineHit(study.lines, view.point(...p), (touch ? 15 : 7) / view.transform().s)
}
function lineEnd(p, touch = false) {
  if (!lineSelected()) return null
  const [x, y] = view.point(...p),
    [l, t, r, b] = study.lines[v.line]
  const a = Math.hypot(x - l, y - t),
    z = Math.hypot(x - r, y - b)
  return Math.min(a, z) <= (touch ? 18 : 9) / view.transform().s ? (a <= z ? 0 : 2) : null
}
function reshapeLine(end, p) {
  const next = study.lines[v.line].slice()
  next.splice(end, 2, ...pointInFilm(view.point(...p)))
  return next
}
function editHandle(p, touch = false) {
  if (!editable()) return null
  return handleAt(
    study.data.boxes[v.selectedBox].xyxy,
    view.point(...p),
    (touch ? 18 : 9) / view.transform().s,
  )
}
function dragRect(action, p) {
  const [x, y] = view.point(...p)
  return adjustBox(
    study.data.boxes[v.selectedBox].xyxy,
    action.handle,
    x - action.start[0],
    y - action.start[1],
    study.data,
  )
}
function clearPointer() {
  drag = pinch = corner = keyPoint = null
  clearTimeout(hoverTimer)
  $('cross').hidden = true
  pointers.clear()
  v.lineDraft = v.draft = null
}
function separation() {
  const [a, b] = pointers.values()
  return Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]))
}
film.oncontextmenu = (e) => {
  if (study?.tone && !marking()) e.preventDefault()
}
film.onpointerdown = (e) => {
  const right = e.button === 2 && study?.tone && !marking()
  if (!canInteract() || (e.button !== 0 && !right)) return
  clearTimeout(hoverTimer)
  $('cross').hidden = true
  keyPoint = null
  view.stop()
  const p = coordinates(e)
  if (v.measure && !pointers.size && !onImage(view.point(...p)))
    return notice('Chọn điểm đo bên trong phim.')
  film.setPointerCapture(e.pointerId)
  pointers.set(e.pointerId, p)
  if (pointers.size > 1) {
    drag = null
    pinch = { distance: separation(), zoom: v.zoom }
    v.lineDraft = v.draft = corner = null
    sync()
    return
  }
  if (!marking()) corner = null
  const handle = editHandle(p, e.pointerType === 'touch')
  if (handle) hoverRib(null)
  drag = {
    p,
    panX: v.panX,
    panY: v.panY,
    start: corner || view.point(...p),
    moved: false,
    handle,
    lineEnd: lineEnd(p, e.pointerType === 'touch'),
    wl: (right || v.windowTool) && study.tone ? startWindow(study.tone, ...p) : null,
  }
}
film.onpointermove = (e) => {
  if (!canInteract() || tour.active()) return
  clearTimeout(hoverTimer)
  const p = coordinates(e)
  if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p)
  if (pinch && pointers.size > 1) {
    view.zoomAt((pinch.zoom * separation()) / pinch.distance)
    return
  }
  if (!drag) {
    if (marking() && corner) {
      draftShape(corner, view.point(...p))
      view.invalidate()
      return
    }
    if (marking() || v.windowTool || e.pointerType === 'touch') return
    if (lineEnd(p) != null || findLine(p) != null) {
      film.dataset.cursor = lineEnd(p) != null ? 'move' : 'hit'
      hoverRib(null)
      return
    }
    const handle = editHandle(p)
    if (handle) {
      film.dataset.cursor = handle
      hoverBox(v.selectedBox)
      return
    }
    const box = hitBox(p)
    film.dataset.cursor = box == null ? '' : 'hit'
    if (box != null) hoverBox(box)
    else {
      const visible =
        v.mask &&
        v.opacity &&
        !v.peek &&
        (v.mode === 'overlay' || (v.mode === 'compare' && p[0] >= view.w * v.split))
      const rib =
        visible && !v.selected && v.selectedBox == null
          ? ribAt(study, ...view.point(...p), study.visible)
          : null
      if (rib !== v.hover || v.hoverBox !== null) {
        hoverRib(null)
        if (rib) hoverTimer = setTimeout(() => hoverRib(rib), 150)
      }
    }
    return
  }
  const dx = p[0] - drag.p[0],
    dy = p[1] - drag.p[1]
  drag.moved ||= Math.hypot(dx, dy) > (drag.handle && e.pointerType === 'mouse' ? 1 : 4)
  if (!drag.moved) return
  if (drag.wl) {
    drag.wl(...p)
    view.invalidate()
  } else if (drag.lineEnd != null) {
    v.lineDraft = reshapeLine(drag.lineEnd, p)
    view.invalidate()
  } else if (drag.handle) {
    v.draft = dragRect(drag, p)
    view.invalidate()
  } else if (marking()) {
    draftShape(drag.start, view.point(...p))
    view.invalidate()
  } else view.change(v.zoom, drag.panX + dx / view.w, drag.panY + dy / view.h)
}
film.onpointerup = (e) => {
  pointers.delete(e.pointerId)
  if (pinch) {
    if (!pointers.size) pinch = null
    return
  }
  if (!drag) return
  const p = coordinates(e),
    action = drag
  drag = null
  if (v.windowTool || action.wl) return
  if (action.lineEnd != null) {
    v.lineDraft = null
    const rect = reshapeLine(action.lineEnd, p)
    if (action.moved && !onImage(view.point(...p))) {
      notice('Điểm đo nằm ngoài phim. Đã giữ số đo cũ.')
      view.invalidate()
    } else if (action.moved && validLine(rect) && edits.measure(v.line, rect)) selectLine(v.line)
    else view.invalidate()
  } else if (action.handle) {
    v.draft = null
    if (action.moved && editable() && edits.edit(v.selectedBox, dragRect(action, p)))
      updatedBoxes(v.selectedBox)
    else view.invalidate()
  } else if (marking()) {
    if (!action.moved && !corner) {
      corner = action.start
      sync()
      return
    }
    commitShape(action.start, view.point(...p))
    view.invalidate()
  } else if (!action.moved) {
    const line = findLine(p, e.pointerType === 'touch')
    if (line != null) return selectLine(line)
    const i = hitBox(p)
    if (i != null) selectBox(i, true)
    else if (editable() || lineSelected()) {
      resetSelection(false)
      sync()
    } else if (
      v.mode !== 'original' &&
      v.mask &&
      v.opacity &&
      (v.mode !== 'compare' || p[0] >= view.w * v.split)
    ) {
      const rib = ribAt(study, ...view.point(...p), study.visible)
      if (rib) selectRib(rib)
      else if (v.selected || v.selectedBox != null) {
        resetSelection()
        sync()
      }
    }
  }
}
film.onpointercancel = () => {
  clearPointer()
  sync()
}
film.onpointerleave = () => {
  clearTimeout(hoverTimer)
  hoverRib(null)
}
film.addEventListener(
  'wheel',
  (e) => {
    if (!canInteract() || e.ctrlKey) return
    e.preventDefault()
    if (drag) return
    tour.stop()
    view.zoomAt(v.zoom * Math.exp(-clamp(e.deltaY, -180, 180) * 0.0018), ...coordinates(e))
  },
  { passive: false },
)

function drawByKeyboard(e) {
  e.preventDefault()
  keyPoint ??= [view.w / 2, view.h / 2]
  const step = e.shiftKey ? 1 : 8
  const [x, y] = keyPoint
  keyPoint = [
    clamp(x + ((e.key === 'ArrowRight') - (e.key === 'ArrowLeft')) * step, 0, view.w),
    clamp(y + ((e.key === 'ArrowDown') - (e.key === 'ArrowUp')) * step, 0, view.h),
  ]
  $('cross').hidden = false
  $('cross').style.left = keyPoint[0] + 'px'
  $('cross').style.top = keyPoint[1] + 'px'
  const point = view.point(...keyPoint)
  if (corner) draftShape(corner, point)
  if (e.key === 'Enter' && !e.repeat) {
    if (corner) {
      commitShape(corner, point)
    } else corner = point
  }
  sync()
}
document.addEventListener('keydown', (e) => {
  if (
    e.defaultPrevented ||
    e.isComposing ||
    e.altKey ||
    !canInteract() ||
    e.target.isContentEditable
  )
    return
  const key = e.key.toLowerCase()
  if (key === 'escape' && e.target.closest('#draft-editor')) {
    openDraft(false)
    return
  }
  if (tour.active()) {
    if (e.key === 'Escape') tour.stop()
    if (e.code === 'Space') {
      e.preventDefault()
      tour.pause()
    }
    return
  }
  if (document.querySelector(':popover-open') || e.target.matches('input, textarea, select')) return
  if (e.metaKey || e.ctrlKey) {
    if (key === 'z' || (key === 'y' && !e.shiftKey)) {
      e.preventDefault()
      if (!e.repeat && !v.peek) stepHistory(key === 'y' || e.shiftKey)
    }
    return
  }
  if (key === 'delete' || key === 'backspace') {
    if ((editable() || lineSelected()) && !drag && !pinch) {
      e.preventDefault()
      if (!e.repeat) lineSelected() ? removeLine() : removeBox(v.selectedBox)
    }
    return
  }
  if (key === 'escape' && (marking() || v.windowTool || drag?.handle || drag?.lineEnd != null)) {
    cancelDraft()
    return
  }
  if (drag || pinch) return
  if (!v.peek && marking() && e.target === film && (e.key.startsWith('Arrow') || e.key === 'Enter'))
    return drawByKeyboard(e)
  if (e.code === 'Space' && !e.target.matches('button')) {
    e.preventDefault()
    if (!v.peek) {
      v.peek = true
      sync()
    }
    return
  }
  if (v.peek) return
  if ((key === '[' || key === ']') && !marking() && study.data.boxes.length) {
    const n = study.data.boxes.length
    const i = key === '[' ? (v.selectedBox ?? 0) - 1 : (v.selectedBox ?? -1) + 1
    if (!e.repeat && (n > 1 || v.selectedBox == null)) selectBox((i + n) % n)
    return
  }
  if (['1', '2', '3'].includes(key)) setMode(modes[Number(key) - 1].dataset.mode)
  if (key === 'b' && !e.repeat) toggleDraw()
  if (!e.repeat) {
    if (key === 'm') toggleDraw(true)
    if (key === 'w') toggleWindow()
    if (key === 'r') openDraft($('draft-editor').hidden)
    if (key === 'p') showPrior()
    if (key === 'a') decide('accepted', e.shiftKey)
    if (key === 'x') decide('rejected', e.shiftKey)
  }
  if (key === 'f' && !e.repeat) $('expand').click()
  if (key === '0') $('reset').click()
  if (key === '+' || key === '=') $('plus').click()
  if (key === '-') $('minus').click()
  if (key === 'escape') {
    if (v.selected || v.selectedBox != null || lineSelected()) {
      resetSelection(!editable() && !lineSelected())
      sync()
    } else if (document.body.classList.contains('focus')) $('expand').click()
  }
  if (key.startsWith('arrow') && e.target === film) {
    e.preventDefault()
    if (editable()) {
      const dx = (key === 'arrowright') - (key === 'arrowleft')
      const dy = (key === 'arrowdown') - (key === 'arrowup')
      const rect = adjustBox(
        study.data.boxes[v.selectedBox].xyxy,
        e.shiftKey ? 'se' : 'move',
        dx,
        dy,
        study.data,
      )
      if (edits.edit(v.selectedBox, rect)) updatedBoxes(v.selectedBox)
      return
    }
    view.change(
      v.zoom,
      v.panX + ((key === 'arrowleft') - (key === 'arrowright')) * 0.08,
      v.panY + ((key === 'arrowup') - (key === 'arrowdown')) * 0.08,
    )
  }
})
function release() {
  if (v.peek) {
    v.peek = false
    sync()
  }
}
window.onkeyup = (e) => {
  if (e.code === 'Space') release()
}
window.onblur = () => {
  clearPointer()
  release()
  sync()
}
window.onbeforeunload = (e) => {
  if (edits?.dirty) {
    e.preventDefault()
    e.returnValue = true
  }
}

function openDraft(open) {
  if (!canInteract()) return
  tour.stop()
  toggleDraft(study, open)
  if (!open) film.focus({ preventScroll: true })
}
$('draft-open').onclick = () => openDraft(true)
$('close-draft').onclick = () => openDraft(false)
$('print').onclick = () => printDraft(study)
const pick = library(dialog, (file, previous) => (previous ? load(file, true) : changeFilm(file)))
function showPrior() {
  if (!canInteract()) return
  if (pair.active()) setMode('overlay')
  else if (pair.prior.study) setMode('paired')
  else pick(true, status?.pacs)
}
$('prior-toggle').onclick = () => {
  if (!pair.active()) showPrior()
}
$('compare-overlay').onclick = () => setMode('compare')
$('swap-prior').onclick = () => pick(true, status?.pacs)
$('drop-prior').onclick = () => {
  setMode('compare')
  pair.set(null)
  sync()
}
function loading(value) {
  busy = value
  $('loader').hidden = !value
  $('empty').hidden = !!study || value
  for (const b of [...modes, ...document.querySelectorAll('.toolbar button'), $('export')])
    b.disabled = value || !study
  for (const el of [$('open'), $('source'), $('demo')]) el.disabled = value
  $('map').inert = $('regions').inert = value || !study
  $('comparebar').inert = $('draft-editor').inert = $('output-actions').inert = value || !study
  $('metadata').hidden = !study
  $('source').textContent = study
    ? study.data.sample
      ? 'Phim mẫu'
      : 'Phim ' + number(sequence - 1)
    : 'Cục bộ'
  $('demo').hidden = !status?.sample
  if (study) sync()
}
async function load(file, previous = false) {
  if (busy) return
  tour.stop()
  clearPointer()
  dismissNotice()
  loading(true)
  try {
    const d = await requestFilm(file, previous)
    const next = await decodeStudy(d, previous)
    const runInfo = previous ? '' : inferenceInfo(d)
    if (previous) {
      view.stop()
      pair.set(next)
      resetSelection(false)
      v.mode = 'paired'
      $('tone-target').value = 'current'
      sync()
      return
    }
    pair.set(null)
    $('tone-target').value = 'current'
    toggleDraft(study, false)
    study = view.study = next
    if (!d.sample) sequence++
    edits = new BoxHistory(study)
    view.stop()
    layers.set(study)
    Object.assign(v, defaults(), { mask: !!study.availableCount, boxes: !!d.boxes.length })
    $('film-title').textContent = 'X-quang ngực' + (d.view ? ' · ' + d.view : '')
    $('film-info').textContent =
      (d.sample ? '' : d.format + ' · ') + d.width + ' × ' + d.height + ' px'
    $('inference-info').textContent = runInfo
    $('sides').hidden = !d.sample
    refreshResults()
    sync()
    if (d.sample && (v.mask || v.boxes)) view.reveal()
    document.querySelector('aside').scrollTop = 0
  } catch (e) {
    const error =
      e instanceof TypeError || e.name === 'EncodingError'
        ? 'Dữ liệu phim không đúng định dạng.'
        : e.message
    notice(error + (study ? ' Vẫn đang hiển thị phim trước đó.' : ''))
  } finally {
    loading(false)
  }
}
function changeFilm(file) {
  if (busy) return
  if (edits?.dirty) {
    openPending = () => load(file)
    dialog('confirm', 'Đổi phim đang đọc?')
  } else load(file)
}
$('leave').onclick = () => {
  const action = openPending
  sheet.close()
  action?.()
}
$('stay').onclick = () => sheet.close()
$('demo').onclick = () => {
  sheet.close()
  changeFilm()
}
$('open').onclick = $('pick').onclick = () => pick(false, status?.pacs)
window.ondragover = (e) => {
  if (e.dataTransfer.types.includes('Files')) {
    e.preventDefault()
    if (!sheet.open) $('drop').hidden = false
  }
}
window.ondragleave = (e) => {
  if (!e.relatedTarget) $('drop').hidden = true
}
window.ondrop = (e) => {
  e.preventDefault()
  $('drop').hidden = true
  if (sheet.open) return
  if (e.dataTransfer.files.length !== 1) {
    notice('Chọn từng phim một.')
    return
  }
  changeFilm(e.dataTransfer.files[0])
}

$('export').onclick = () => {
  const d = study.data
  const hasSeg = !!study.availableCount
  $('segmented').disabled = !hasSeg
  $('binary').hidden = !hasSeg || !v.selected || !study.masks[ribs.indexOf(v.selected)]?.count
  if (!$('binary').hidden) $('binary').firstChild.textContent = 'Mask nhị phân ' + v.selected + ' '
  const nativeMask = $('association-mask')
  nativeMask.hidden = !v.selected || !d.association_masks_native?.[v.selected]
  if (!nativeMask.hidden) nativeMask.firstChild.textContent = 'Mask dùng để liên kết ' + v.selected + ' '
  const visible = v.boxes
    ? d.boxes.filter((b, i) => study.reviews[i].decision !== 'rejected').length
    : 0
  $('composite').disabled = !((v.mask && hasSeg && v.opacity) || visible || study.lines.length)
  $('report').firstChild.textContent = 'Báo cáo nháp, số đo và dữ liệu '
  const layers = [
    v.mask && hasSeg && v.opacity
      ? study.visible.size + ' lớp xương ở độ phủ ' + v.opacity + '%'
      : '',
    visible ? visible + ' khung' : '',
    study.lines.length ? study.lines.length + ' phép đo' : '',
  ].filter(Boolean)
  $('export-note').textContent =
    (d.sample ? 'Phim mẫu có khung minh họa. ' : '') +
    (pair.prior.study ? 'Chỉ xuất phim hiện tại. ' : '') +
    (study.reviews.some((r) => r.decision === 'rejected')
      ? 'Khung bị bác bỏ chỉ giữ trong JSON. '
      : '') +
    (layers.length
      ? 'Ảnh chú thích dùng ' + layers.join(' và ') + '.'
      : 'Bật lớp phủ hoặc khoanh vùng để xuất ảnh chú thích.')
  dialog('downloads', 'Xuất kết quả')
}
function save(blob, filename) {
  const a = document.createElement('a')
  a.download = filename
  a.href = URL.createObjectURL(blob)
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 5000)
}
for (const id of ['segmented', 'report', 'composite', 'binary', 'association-mask'])
  $(id).onclick = async () => {
    const report = study.data
    const name = 'RibMap-X-' + (report.sample ? 'mau-' : 'phim-' + number(sequence - 1) + '-') + id
    sheet.close()
    try {
      if (id === 'report') {
        const payload = {
          ...report,
          ...summary(study),
          usage: 'research only',
          box_format: 'xyxy original pixels',
          visible_ribs: v.mask && v.opacity ? ribs.filter((rib) => study.visible.has(rib)) : [],
        }
        save(
          new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }),
          name + '.json',
        )
        edits.markSaved()
      } else if (id === 'association-mask') {
        const rib = v.selected
        const bytes = Uint8Array.from(atob(report.association_masks_native[rib]), (c) => c.charCodeAt(0))
        save(new Blob([bytes], { type: 'image/png' }), name + '-' + rib + '.png')
      } else if (id === 'binary') {
        const rib = v.selected
        save(await binaryMask(study, rib), name + '-' + rib + '.png')
      } else {
        const blob = await exportedImage(study, { ...v }, id)
        save(blob, name + '.png')
      }
    } catch {
      notice('Không thể xuất kết quả. Thử lại trên máy có đủ bộ nhớ.')
    }
  }

async function boot() {
  loading(true)
  try {
    status = await (await fetch('/api/status')).json()
  } catch {
    notice('Không kết nối được máy chủ cục bộ.')
  }
  loading(false)
  if (status?.sample) load()
  else {
    $('seg-note').hidden = false
    $('seg-note').textContent = 'Mở phim để xem phân đoạn.'
    $('det-note').textContent = 'Mở phim để xem các vùng đánh dấu.'
    $('show-box').checked = $('show-mask').checked = false
  }
}
boot()
