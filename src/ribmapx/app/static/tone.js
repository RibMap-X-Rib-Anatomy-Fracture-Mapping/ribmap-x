import { $ } from './film.js'

export function toneControls(view, pair, toggleWindow, notify) {
  const target = () => (pair.active() && $('tone-target').value === 'prior' ? pair.prior : view)
  const preset = $('window-preset')
  function labels() {
    $('window-info').textContent = view.study?.tone?.describe() || ''
    $('prior-window').textContent = pair.prior.study?.tone?.describe() || ''
  }
  function update() {
    const pane = target()
    const tone = pane.study?.tone
    $('tone-pane').hidden = !pair.active()
    $('window-group').hidden = !tone
    for (const key of ['brightness', 'contrast', 'invert']) {
      $(key).closest('label').hidden = !!tone && key !== 'invert'
    }
    if (tone) {
      const active = tone.setting
      preset.replaceChildren(...tone.options.map((o, i) => new Option(o.name, String(i))))
      if (!active.name) preset.add(new Option('Tùy chỉnh · ' + active.kind, 'custom'))
      preset.value = active.name ? String(tone.options.indexOf(active)) : 'custom'
      $('ww').value = active.width ?? ''
      $('wc').value = active.center ?? ''
      $('ww').disabled = $('wc').disabled = active.kind === 'LUT'
      $('window-drag').setAttribute('aria-pressed', String(view.state.windowTool))
    }
    for (const key of ['brightness', 'contrast']) {
      const el = $(key)
      el.value = pane.state[key]
      el.style.setProperty('--value', (100 * (el.value - el.min)) / (el.max - el.min) + '%')
      el.nextElementSibling.value = pane.state[key] + '%'
    }
    $('invert').checked = pane.state.invert
    labels()
  }
  $('tone-target').onchange = update
  $('adjust').addEventListener('beforetoggle', (e) => {
    if (e.newState === 'open') update()
  })
  $('window-drag').onclick = () => {
    $('adjust').hidePopover()
    toggleWindow()
  }
  function change() {
    target().invalidate()
    view.invalidate()
    update()
  }
  preset.onchange = () => {
    const tone = target().study.tone
    if (preset.value !== 'custom') tone.setting = tone.options[Number(preset.value)]
    change()
  }
  $('ww').onchange = $('wc').onchange = () => {
    if (!target().study.tone.set($('ww').valueAsNumber, $('wc').valueAsNumber))
      notify('Kiểm tra Width và Level. Width của LINEAR tối thiểu là 1.')
    change()
  }
  for (const k of ['brightness', 'contrast'])
    $(k).oninput = () => {
      target().state[k] = Number($(k).value)
      change()
    }
  $('invert').onchange = () => {
    target().state.invert = $('invert').checked
    change()
  }
  function restore(pane) {
    Object.assign(pane.state, { brightness: 100, contrast: 100, invert: false })
    const t = pane.study?.tone
    if (t) t.setting = t.options[0]
    pane.invalidate()
  }
  $('clear-adjust').onclick = () => {
    restore(target())
    change()
  }
  return {
    labels,
    update,
    reset: () => {
      restore(view)
      restore(pair.prior)
      $('tone-target').value = 'current'
      labels()
    },
  }
}
