// A rotatable schematic for channel selection. No patient geometry is inferred.
const clamp = (x, min, max) => Math.min(max, Math.max(min, x))
export const reduced = matchMedia('(prefers-reduced-motion: reduce)')
export const ribs = Array.from({ length: 20 }, (_, i) => (i < 10 ? 'R' : 'L') + ((i % 10) + 1))

// Width, depth, vertebral height, anterior drop and costal end angle.
// The posterior arcs rise before turning anteriorly. The lower arcs fall away
// from the sternum. All dimensions are relative illustration coordinates.
const profile = [
  [38, 41, -95, 38, 2.67],
  [55, 53, -80, 46, 2.7],
  [70, 61, -65, 52, 2.71],
  [81, 68, -50, 57, 2.7],
  [90, 73, -35, 61, 2.67],
  [97, 76, -19, 65, 2.61],
  [101, 78, -3, 71, 2.51],
  [103, 79, 14, 76, 2.4],
  [102, 79, 31, 84, 2.27],
  [99, 76, 48, 92, 2.14],
]

export function makeAtlas(onHover, onSelect) {
  const canvas = document.querySelector('#anatomy')
  const ctx = canvas.getContext('2d')
  const caption = document.querySelector('#atlas-caption')
  const buttons = ribs.map((rib, i) => {
    const b = document.createElement('button')
    b.type = 'button'
    b.textContent = (i % 10) + 1
    b.setAttribute('aria-label', 'Xương sườn ' + ((i % 10) + 1) + (i < 10 ? ' bên phải' : ' bên trái'))
    b.onpointerenter = () => onHover(rib)
    b.onpointerleave = () => onHover(null)
    b.onfocus = () => onHover(rib)
    b.onblur = () => onHover(null)
    b.onclick = () => onSelect(rib)
    document.querySelector(i < 10 ? '#right-ribs' : '#left-ribs').append(b)
    return b
  })

  const points = ribs.map((rib, index) => {
    const [radius, depth, level, drop, end] = profile[index % 10]
    const side = index < 10 ? -1 : 1
    return Array.from({ length: 61 }, (_, i) => {
      const k = i / 60,
        a = k * end
      const neck = Math.exp(-k * 19)
      const x = side * (11 * neck + (radius - 11 * neck) * Math.sin(a) ** 0.88)
      const z = -depth * Math.cos(a) + neck * (depth - 61) - 10 * Math.sin(2 * a)
      const y =
        level + drop * (1 - Math.cos(a)) * 0.5 - 17 * Math.sin(1.86 * a) - 6 * Math.sin(a) - 14 * k ** 8
      const r =
        (4 + 0.52 * Math.sin(a) + 1.3 * Math.exp(-k * 22) + 0.6 * k * k) *
        (1 - 0.22 * Math.exp(-((k - 0.12) ** 2) * 180))
      return { x, y, z, r, k }
    })
  })
  let active,
    selected,
    marked = [],
    theta = -0.055,
    target = theta,
    frame,
    intro = 0
  let w = 0,
    h = 0,
    scale = 1,
    projected = [],
    tourAngle = null
  function project({ x, y, z, r, k }, angle) {
    const u = Math.cos(angle) * x + Math.sin(angle) * z
    const v = Math.cos(angle) * z - Math.sin(angle) * x
    const depthScale = 1 + v * 0.00094
    return { x: u * depthScale, y: (y - 5 + v * 0.085) * depthScale, z: v, r: r * depthScale, k }
  }

  // Smooth variable-width ribbons, with an offset highlight for the upper cortex.
  function ribbon(p, back, lit, opacity) {
    const a = p[0],
      b = p[p.length - 1]
    const gradient = ctx.createLinearGradient(a.x, a.y, b.x, b.y)
    const palette = lit
      ? back
        ? ['#c55d37', '#ef884c', '#ffac76']
        : ['#ffac70', '#ff9054', '#ffbd8e']
      : back
        ? ['#55595b', '#777c81', '#b3b6b5']
        : ['#adb1b0', '#e4e2db', '#b9b8b2']
    palette.forEach((color, i) => gradient.addColorStop(i * 0.5, color))
    const upper = [],
      lower = []
    for (let i = 0; i < p.length; i++) {
      const d = p[i],
        before = p[Math.max(0, i - 1)],
        after = p[Math.min(p.length - 1, i + 1)]
      let dx = after.x - before.x,
        dy = after.y - before.y
      const len = Math.hypot(dx, dy) || 1
      dx /= len
      dy /= len
      const radius = d.r * (back ? 0.93 : 1)
      const ox = -dy * radius,
        oy = dx * radius
      upper.push([d.x + ox, d.y + oy])
      lower.push([d.x - ox, d.y - oy])
    }
    const path = new Path2D()
    upper.forEach(([x, y]) => path.lineTo(x, y))
    lower.reverse().forEach(([x, y]) => path.lineTo(x, y))
    path.closePath()
    ctx.globalAlpha = opacity
    ctx.fillStyle = gradient
    ctx.fill(path)
    ctx.save()
    ctx.clip(path)
    ctx.lineJoin = 'round'
    for (const [offset, width, color] of [
      [-1, 3.8, '#00000039'],
      [-0.65, 1.6, '#00000035'],
      [0.65, 2.7, '#ffffff40'],
      [0.65, 0.9, '#fff9ea60'],
    ]) {
      ctx.translate(0, offset)
      ctx.lineWidth = width
      ctx.strokeStyle = color
      ctx.stroke(path)
      ctx.translate(0, -offset)
    }
    ctx.restore()
    ctx.globalAlpha = 1
  }
  function spine(angle) {
    for (let i = 12; i >= 0; i--) {
      const { x, y } = project({ x: 0, y: -100 + i * 16.4, z: -62, r: 0 }, angle)
      const w = 9 + i * 0.36
      const g = ctx.createLinearGradient(x - w, y, x + w, y)
      g.addColorStop(0, '#35383b')
      g.addColorStop(0.25, '#626566')
      g.addColorStop(0.55, '#717574')
      g.addColorStop(1, '#393b3d')
      ctx.fillStyle = g
      ctx.beginPath()
      ctx.moveTo(x - w, y)
      ctx.quadraticCurveTo(x, y + 3, x + w, y)
      ctx.lineTo(x + w - 1, y + 5)
      ctx.lineTo(x + w + 1, y + 13)
      ctx.quadraticCurveTo(x, y + 17, x - w - 1, y + 13)
      ctx.lineTo(x - w + 1, y + 6)
      ctx.closePath()
      ctx.fill()
      ctx.strokeStyle = '#81848488'
      ctx.lineWidth = 0.7
      ctx.stroke()
    }
  }
  function sternum(angle) {
    const front = project({ x: 0, y: 0, z: 76, r: 0 }, angle)
    // Costal cartilages link ribs 1–7 to the sternum. The false ribs
    // join the costal margin on their own side, not the sternum.
    ctx.lineCap = 'round'
    for (let i = 0; i < 20; i++) {
      const end = projected[i].at(-1),
        k = i % 10,
        side = i < 10 ? -1 : 1
      const joint =
        k < 7
          ? project({ x: side * 7, y: [-59, -38, -17, 1, 17, 28, 35][k], z: 76, r: 0 }, angle)
          : projected[i - 1].at(-1)
      const dx = joint.x - end.x
      ctx.beginPath()
      ctx.moveTo(end.x, end.y)
      ctx.bezierCurveTo(
        end.x + dx * 0.52,
        end.y - 5,
        joint.x - dx * 0.53,
        joint.y + 4,
        joint.x,
        joint.y,
      )
      ctx.lineWidth = 6.9
      ctx.strokeStyle = active ? '#424544' : '#868981'
      ctx.stroke()
      ctx.lineWidth = 3.2
      ctx.strokeStyle = active ? '#595a58' : '#a4a6a0'
      ctx.stroke()
    }
    ctx.lineCap = 'butt'
    ctx.save()
    ctx.translate(front.x, front.y)
    ctx.scale(Math.cos(angle), 1)
    const g = ctx.createLinearGradient(-13, 0, 13, 0)
    g.addColorStop(0, '#888b86')
    g.addColorStop(0.37, '#d5d5ce')
    g.addColorStop(0.72, '#b9b9b3')
    g.addColorStop(1, '#7b7c78')
    ctx.fillStyle = g
    if (active) ctx.globalAlpha = 0.57
    ctx.fill(
      new Path2D(
        'M-10 -68 Q0 -62 10 -68 L14 -63 Q10 -61 13 -55 Q7 -48 8 -38 L-8 -38 Q-7 -48 -13 -55 Q-10 -61 -14 -63Z M-7 -37 L7 -37 Q6 -28 9 -19 Q7 -15 9 -10 L9 10 Q11 22 7 31 L3 35 Q3 43 0 48 L-4 35 L-8 32 L-10 24 Q-8 18 -10 11 L-9 -12 Q-7 -17 -9 -20Z',
      ),
    )
    ctx.restore()
  }
  function render(time) {
    frame = 0
    const t = intro ? clamp((time - intro) / 1400, 0, 1) : 1
    if (t === 1) intro = 0
    theta += (target - theta) * (reduced.matches ? 1 : 0.115)
    const angle = tourAngle ?? theta + 1.35 * (1 - t) ** 4
    ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0)
    ctx.clearRect(0, 0, w, h)
    ctx.translate(w / 2, h / 2)
    ctx.scale(scale, scale)
    projected = points.map((arc, index) =>
      arc.map((p) => {
        const point = project(p, angle)
        point.y += (1 - t) ** 3 * ((index % 10) - 4) * 11
        return point
      }),
    )
    spine(angle)
    const parts = []
    projected.forEach((p, i) => {
      let j = p.reduce((best, v, j) => (Math.abs(v.x) > Math.abs(p[best].x) ? j : best), 0)
      j = clamp(j, 2, 58)
      for (const [back, arc] of [
        [true, p.slice(0, j + 2)],
        [false, p.slice(j)],
      ]) {
        parts.push({ i, back, arc, depth: arc[Math.floor(arc.length * 0.6)].z })
      }
    })
    parts.sort((a, b) => a.depth - b.depth)
    for (const { i, back, arc } of parts) {
      const bright = active ? ribs[i] === active : marked.includes(ribs[i])
      ribbon(arc, back, bright, active && !bright ? 0.46 : 1)
    }
    sternum(angle)
    if (t < 1 || Math.abs(target - theta) > 0.001) invalidate()
  }
  function invalidate() {
    if (!frame && w && h) frame = requestAnimationFrame(render)
  }
  function resize() {
    w = canvas.clientWidth
    h = canvas.clientHeight
    scale = Math.max(0.05, Math.min((w - 83) / 230, (h - 6) / 251))
    canvas.width = w * Math.min(devicePixelRatio * 1.5, 3)
    canvas.height = h * Math.min(devicePixelRatio * 1.5, 3)
    invalidate()
  }
  new ResizeObserver(resize).observe(canvas)
  function pick(e) {
    const u = (e.offsetX - w / 2) / scale,
      v = (e.offsetY - h / 2) / scale
    let distance = 9,
      hit = null
    for (let i = 0; i < projected.length; i++)
      for (const p of projected[i]) {
        const d = Math.hypot(u - p.x, v - p.y) - p.z * 0.015
        if (d < distance) {
          distance = d
          hit = ribs[i]
        }
      }
    return hit
  }
  canvas.onpointermove = (e) => {
    if (e.pointerType === 'touch') return
    if (!reduced.matches) target = -0.055 + (e.offsetX / w - 0.5) * 0.48
    const hit = pick(e)
    canvas.style.cursor = hit ? 'pointer' : 'default'
    onHover(hit)
    invalidate()
  }
  canvas.onpointerleave = () => {
    target = -0.055
    onHover(null)
    invalidate()
  }
  canvas.onclick = (e) => {
    const id = pick(e)
    if (id) onSelect(id)
  }
  return {
    refresh(boxes, available, animate) {
      marked = boxes.map((b) => b.rib)
      buttons.forEach((b, i) => {
        b.classList.toggle('marked', marked.includes(ribs[i]))
        b.toggleAttribute('data-missing', !available[i])
        b.disabled = !available[i]
      })
      intro = animate && !reduced.matches ? performance.now() : 0
      invalidate()
    },
    focus(rib, pinned) {
      if (active === rib && selected === pinned) return
      active = rib
      selected = pinned
      caption.textContent = active || ''
      buttons.forEach((b, i) => {
        b.classList.toggle('active', active === ribs[i])
        b.setAttribute('aria-pressed', String(pinned === ribs[i]))
      })
      invalidate()
    },
    orbit(angle) {
      tourAngle = angle
      invalidate()
    },
  }
}
