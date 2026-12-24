import { $, defaults, Viewport, clamp } from './film.js'
import { startWindow } from './windowing.js'

// A linked view shares relative zoom and the image fraction under the center.
// It does not register anatomy or transfer annotations to the other acquisition.
function follow(src, dst) {
  if (!src.w || !src.h || !dst.w || !dst.h) return
  const a = src.study.data,
    b = dst.study.data,
    z = src.state.zoom
  const scale = src.transform().s
  const target = Math.min(dst.w / b.width, dst.h / b.height) * z
  const px = (src.state.panX * src.w) / (scale * a.width)
  const py = (src.state.panY * src.h) / (scale * a.height)
  const x = (px * target * b.width) / dst.w,
    y = (py * target * b.height) / dst.h
  dst.change(z, x, y)
}

export function comparison(current, interact, toneChanged) {
  const film = $('prior')
  const prior = new Viewport(film, defaults(), () => {})
  let linked = true,
    drag
  const active = () => current.state.mode === 'paired' && !!prior.study
  const link = () => {
    $('linked').setAttribute('aria-pressed', String(linked))
    $('linked').textContent = linked ? 'Đồng bộ' : 'Độc lập'
    if (linked && active()) follow(current, prior)
  }
  $('linked').onclick = () => {
    linked = !linked
    link()
  }
  function moved() {
    if (linked && active()) {
      current.stop()
      follow(prior, current)
    }
  }
  film.oncontextmenu = (e) => {
    if (prior.study?.tone) e.preventDefault()
  }
  film.onpointerdown = (e) => {
    if (!interact() || !active()) return
    const right = e.button === 2 && prior.study.tone
    if (e.button !== 0 && !right) return
    film.setPointerCapture(e.pointerId)
    prior.stop()
    const tone = prior.study.tone
    drag = {
      x: e.clientX,
      y: e.clientY,
      panX: prior.state.panX,
      panY: prior.state.panY,
      wl: (right || current.state.windowTool) && tone ? startWindow(tone, e.clientX, e.clientY) : null,
    }
  }
  film.onpointermove = (e) => {
    if (!drag || !film.hasPointerCapture(e.pointerId)) return
    if (drag.wl) {
      drag.wl(e.clientX, e.clientY)
      prior.invalidate()
      toneChanged()
    } else {
      prior.change(
        prior.state.zoom,
        drag.panX + (e.clientX - drag.x) / prior.w,
        drag.panY + (e.clientY - drag.y) / prior.h,
      )
      moved()
    }
  }
  film.onpointerup = film.onpointercancel = () => {
    drag = null
  }
  film.onwheel = (e) => {
    if (!interact() || e.ctrlKey || !active()) return
    e.preventDefault()
    const r = film.getBoundingClientRect()
    prior.zoomAt(
      prior.state.zoom * Math.exp(-clamp(e.deltaY, -180, 180) * 0.0018),
      e.clientX - r.left,
      e.clientY - r.top,
    )
    moved()
  }
  function set(study) {
    prior.stop()
    prior.study = study
    Object.assign(prior.state, defaults(), { mode: 'original', boxes: false, mask: false })
    drag = null
    linked = true
    link()
    $('prior-info').textContent = study
      ? [study.data.format, study.data.view, study.data.width + ' × ' + study.data.height + ' px']
          .filter(Boolean)
          .join(' · ')
      : ''
    $('prior-toggle').textContent = study ? 'Hai phim' : 'Mở phim trước'
    if (!study) prior.ctx.clearRect(0, 0, film.width, film.height)
    prior.invalidate()
  }
  function update() {
    const paired = active()
    $('comparebar').hidden = !paired && current.state.mode !== 'compare'
    $('compare-overlay').setAttribute('aria-pressed', String(!paired))
    $('prior-toggle').setAttribute('aria-pressed', String(paired))
    $('paired-options').hidden = !paired
    $('prior-wrap').hidden = !paired
    $('stage').classList.toggle('paired', paired)
    $('slot').classList.toggle('paired', paired)
    $('pair-current').hidden = !paired
    $('prior').dataset.cursor = current.state.windowTool && prior.study?.tone ? 'window' : ''
  }
  return {
    set,
    update,
    active,
    prior,
    track: () => {
      if (active() && linked) follow(current, prior)
    },
    reset: () => {
      if (prior.study) {
        Object.assign(prior.state, { zoom: 1, panX: 0, panY: 0 })
        prior.invalidate()
        if (prior.study.tone) prior.study.tone.setting = prior.study.tone.options[0]
      }
    },
  }
}
