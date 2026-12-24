// DICOM PS3.3 C.11.2. Clip only at display time, after the modality transform.
function unpack(text, ArrayType) {
  const source = atob(text)
  const bytes = new Uint8Array(source.length)
  for (let i = 0; i < source.length; i++) bytes[i] = source.charCodeAt(i)
  return new ArrayType(bytes.buffer)
}

export function shade(x, { kind, width: w, center: c }) {
  if (kind === 'SIGMOID') return 1 / (1 + Math.exp((-4 * (x - c)) / w))
  if (kind === 'LINEAR' && w === 1) return Number(x > c - 0.5)
  const value = kind === 'LINEAR' ? (x - c + 0.5) / (w - 1) + 0.5 : (x - c) / w + 0.5
  return Math.max(0, Math.min(1, value))
}

export function windowedImage(data) {
  const { indices, values, presets, inverse } = data.display
  const index = unpack(indices, Uint16Array)
  const axis = unpack(values, Float64Array)
  if (index.length !== data.width * data.height || !axis.length || axis.length > 65536)
    throw Error('Dữ liệu mức xám không khớp kích thước phim.')
  const levels = new Uint32Array(axis.length)
  let lo = Infinity,
    hi = -Infinity
  for (const value of axis) {
    lo = Math.min(lo, value)
    hi = Math.max(hi, value)
  }
  const full = { kind: 'LINEAR_EXACT', width: hi - lo, center: (hi + lo) / 2, name: 'Toàn dải' }
  const options = presets.map((p, i) =>
    p.kind === 'LUT'
      ? { kind: p.kind, name: 'VOI LUT ' + (i + 1), levels: unpack(p.levels, Uint8Array) }
      : { ...p, name: 'DICOM ' + (i + 1) + ' · ' + p.kind },
  )
  options.push(full)
  const canvas = document.createElement('canvas')
  canvas.width = data.width
  canvas.height = data.height
  const ctx = canvas.getContext('2d', { alpha: false })
  const frame = ctx.createImageData(data.width, data.height)
  const pixels = new Uint32Array(frame.data.buffer)
  let drawn
  const tone = {
    canvas,
    options,
    full,
    setting: options[0],
    set(width, center) {
      const kind = this.setting.kind === 'LUT' ? 'LINEAR_EXACT' : this.setting.kind
      if (
        !Number.isFinite(width) ||
        !Number.isFinite(center) ||
        width <= 0 ||
        (kind === 'LINEAR' && width < 1)
      )
        return false
      this.setting = { kind, width, center }
      return true
    },
    render() {
      if (drawn === this.setting) return
      drawn = this.setting
      for (let i = 0; i < axis.length; i++) {
        const value = drawn.kind === 'LUT' ? drawn.levels[i] : Math.round(shade(axis[i], drawn) * 255)
        levels[i] = 0xff000000 | ((inverse ? 255 - value : value) * 0x010101)
      }
      for (let i = 0; i < index.length; i++) pixels[i] = levels[index[i]]
      ctx.putImageData(frame, 0, 0)
    },
    describe() {
      if (this.setting.kind === 'LUT') return this.setting.name
      return 'W ' + pretty(this.setting.width) + '   L ' + pretty(this.setting.center)
    },
  }
  tone.render()
  return tone
}

function pretty(x) {
  return Number(x.toPrecision(6))
}

export function startWindow(tone, x, y) {
  const base = tone.setting.kind === 'LUT' ? tone.full : tone.setting
  return (a, b) => {
    const width = base.width * Math.pow(2, (a - x) / 160)
    tone.set(
      Math.max(base.kind === 'LINEAR' ? 1 : 1e-8, width),
      base.center + ((y - b) * base.width) / 350,
    )
  }
}
