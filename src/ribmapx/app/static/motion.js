import { $, clamp } from './film.js'
import { reduced } from './atlas.js'

// Live, interruptible camera sequence over the local sample, never an uploaded case.
export function makeTour(view, atlas, sync) {
  const v = view.state,
    scrub = $('scrub'),
    duration = Number(scrub.max)
  let start, paused, animation, saved
  const lerp = (from, to, t) => from.map((x, i) => x + (to[i] - x) * t)
  const smooth = (time, t0, t1) => {
    const x = clamp((time - t0) / (t1 - t0), 0, 1)
    return reduced.matches ? Number(x === 1) : x * x * x * (10 + x * (-15 + x * 6))
  }
  const update = (now) => {
    const t = Math.max(0, (paused || now) - start)
    if (t >= duration) {
      stop()
      return
    }
    const boxes = view.study.data.boxes
    const first = view.target(boxes[0], 2.45),
      last = view.target(boxes[1], 2.6)
    const home = [1, 0, 0],
      beat = t < 3100 ? 0 : t < 5900 ? 1 : t < 8900 ? 2 : t < 12200 ? 3 : 4
    const captions = [
      'Phim ngực thẳng PA',
      'Phân đoạn từng xương sườn',
      'Xương sườn 6 bên phải',
      'Xương sườn 8 bên trái',
      'Đối chiếu với ảnh gốc',
    ]
    const u = smooth(t, 1300, 4200)
    const path =
      t < 8000
        ? lerp(home, first, smooth(t, 5300, 7200))
        : t < 9400
          ? lerp(first, home, smooth(t, 8000, 9400))
          : t < 11300
            ? lerp(home, last, smooth(t, 9400, 10900))
            : lerp(last, home, smooth(t, 11300, 13000))
    v.reveal = t < 4300 ? u : null
    v.selectedBox = beat === 2 ? 0 : beat === 3 ? 1 : null
    v.selected = boxes[v.selectedBox]?.rib || null
    v.mode = t >= 13000 ? 'compare' : 'overlay'
    v.split = 1 - smooth(t, 13000, 14600) * 0.68 - smooth(t, 14600, 16000) * 0.32
    v.boxes = t >= 4400
    const orbit = Math.sin((t / duration) * Math.PI * 4) * 0.52
    atlas.orbit(reduced.matches ? 0 : orbit)
    view.change(...path)
    if ($('caption').textContent !== captions[beat]) $('caption').textContent = captions[beat]
    scrub.value = t
    scrub.style.setProperty('--value', (100 * t) / duration + '%')
    sync()
    if (!paused) animation = requestAnimationFrame(update)
  }
  function play() {
    if (saved || !view.study?.data.sample) return
    view.stop()
    saved = {
      ...v,
      hover: null,
      hoverBox: null,
      draw: false,
      measure: false,
      lineDraft: null,
      windowTool: false,
      draft: null,
    }
    Object.assign(v, {
      mask: true,
      touring: true,
      measure: false,
      lineDraft: null,
      windowTool: false,
      draw: false,
      peek: false,
      hover: null,
      hoverBox: null,
      brightness: 100,
      contrast: 100,
      opacity: 58,
      invert: false,
    })
    $('tour').hidden = false
    $('play').disabled = true
    $('pause').textContent = 'Tạm dừng'
    $('pause').focus({ preventScroll: true })
    start = performance.now()
    paused = 0
    animation = requestAnimationFrame(update)
  }
  function stop() {
    if (!saved) return
    cancelAnimationFrame(animation)
    Object.assign(v, saved)
    saved = null
    $('tour').hidden = true
    $('play').disabled = false
    atlas.orbit(null)
    sync()
  }
  function pause() {
    if (!saved) return
    if (paused) {
      start += performance.now() - paused
      paused = 0
      animation = requestAnimationFrame(update)
    } else {
      paused = performance.now()
      cancelAnimationFrame(animation)
    }
    $('pause').textContent = paused ? 'Tiếp tục' : 'Tạm dừng'
  }
  $('play').onclick = play
  $('stop').onclick = stop
  $('pause').onclick = pause
  scrub.oninput = () => {
    if (!saved) return
    if (!paused) pause()
    start = paused - Math.min(duration - 1, Number(scrub.value))
    update(paused)
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && !paused) pause()
  })
  document.addEventListener(
    'pointerdown',
    (e) => {
      if (!e.target.closest('#tour')) stop()
    },
    true,
  )
  return { stop, pause, active: () => !!saved }
}
