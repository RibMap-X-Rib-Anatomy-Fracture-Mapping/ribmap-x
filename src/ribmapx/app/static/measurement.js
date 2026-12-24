// Distances use source pixel centers. DICOM spacing is [row, column].
function length([x, y, r, b], pitch = [1, 1]) {
  return Math.hypot((r - x) * pitch[1], (b - y) * pitch[0])
}
export function calibrated(study, ref, mm) {
  const pitch = study.spacing?.pitch || [1, 1]
  const factor = mm / length(ref, pitch)
  return { source: 'MANUAL', pitch: pitch.map((x) => x * factor), reference: ref, reference_mm: mm }
}
export function distance(line, calibration) {
  return {
    points: line,
    pixels: length(line),
    mm: calibration ? length(line, calibration.pitch) : null,
  }
}
export function reading(line, calibration) {
  const { mm, pixels } = distance(line, calibration)
  return (
    (mm ?? pixels).toLocaleString('vi-VN', { maximumFractionDigits: 2 }) + (mm === null ? ' px' : ' mm')
  )
}
export function lineHit(lines, [x, y], radius) {
  for (let i = lines.length - 1; i >= 0; i--) {
    const [a, b, c, d] = lines[i]
    const dx = c - a,
      dy = d - b
    const t = Math.min(1, Math.max(0, ((x - a) * dx + (y - b) * dy) / (dx * dx + dy * dy)))
    if (Math.hypot(x - a - t * dx, y - b - t * dy) <= radius) return i
  }
  return null
}

export function paintLines(ctx, study, v, s, exporting) {
  const draw = (line, active) => {
    const [x, y, r, b] = line.map((n) => n * s)
    const text = reading(line, study.calibration)
    ctx.save()
    ctx.font = '700 13px Manrope, sans-serif'
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    const width = ctx.measureText(text).width + 16
    const cx = Math.max(width / 2, Math.min(s * study.data.width - width / 2, (x + r) / 2))
    const cy = Math.max(
      12,
      Math.min(s * study.data.height - 12, (y + b) / 2 + ((y + b) / 2 < 38 ? 21 : -21)),
    )
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.lineTo(r, b)
    ctx.lineWidth = 3.5
    ctx.strokeStyle = '#121617ba'
    ctx.stroke()
    ctx.lineWidth = 1.7
    ctx.strokeStyle = active ? '#fff' : '#f7db91'
    ctx.stroke()
    for (const [a, c] of [
      [x, y],
      [r, b],
    ]) {
      ctx.fillStyle = '#161514'
      ctx.beginPath()
      ctx.arc(a, c, active ? 4.5 : 3, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()
    }
    ctx.fillStyle = active ? '#f7db91' : '#181616ed'
    ctx.fillRect(cx - width / 2, cy - 11, width, 22)
    ctx.fillStyle = active ? '#141414' : '#f7db91'
    ctx.fillText(text, cx, cy)
    ctx.restore()
  }
  study.lines?.forEach((line, i) => {
    const selected = !exporting && v.line === i
    draw(selected && v.lineDraft ? v.lineDraft : line, selected)
  })
  if (!exporting && v.lineDraft && v.line == null) draw(v.lineDraft, true)
}
