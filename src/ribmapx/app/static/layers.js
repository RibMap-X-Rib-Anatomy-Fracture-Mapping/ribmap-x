import { ribs } from './atlas.js'
import { $, canvas } from './film.js'

// Visibility is a display filter. It must not change the underlying bitmaps,
// manual center lookup, or any decision returned by the server.
export function maskControls(onChange) {
  const panel = $('layers')
  const controls = []
  let study
  function add(parent, name, text, group) {
    const button = document.createElement('button')
    button.type = 'button'
    button.textContent = text
    button.setAttribute('aria-label', name)
    button.onclick = () => {
      const visible = button.getAttribute('aria-pressed') !== 'true'
      for (const rib of group) {
        if (visible && study.masks[ribs.indexOf(rib)].count) study.visible.add(rib)
        else study.visible.delete(rib)
      }
      update()
      onChange()
    }
    parent.append(button)
    controls.push({ button, group })
  }
  for (const side of ['R', 'L']) {
    const row = document.createElement('div')
    const group = ribs.filter((rib) => rib.startsWith(side))
    add(row, side === 'R' ? 'Bên phải' : 'Bên trái', side, group)
    for (const rib of group) add(row, rib, rib.slice(1), [rib])
    panel.append(row)
  }
  add(panel, 'Tất cả xương', 'Tất cả', ribs)

  function update() {
    const { masks, all, visible } = study
    for (const { button, group } of controls) {
      const available = group.filter((rib) => masks[ribs.indexOf(rib)].count)
      const count = available.filter((rib) => visible.has(rib)).length
      button.disabled = !available.length
      button.setAttribute(
        'aria-pressed',
        !count ? 'false' : count === available.length ? 'true' : 'mixed',
      )
    }
    $('layer-count').textContent = visible.size + '/20'
    if (visible.size === study.availableCount) study.filtered = all
    else {
      if (!study.filtered || study.filtered === all) study.filtered = canvas(all.width, all.height)
      const ctx = study.filtered.getContext('2d')
      ctx.clearRect(0, 0, all.width, all.height)
      masks.forEach((mask, i) => {
        if (visible.has(ribs[i])) ctx.drawImage(mask.layer, 0, 0)
      })
    }
  }
  return {
    set(next, { preserve = false } = {}) {
      study = next
      if (preserve && study.visible instanceof Set && study.filtered) {
        panel.hidden = !study.availableCount
        if (!panel.hidden) update()
        return
      }
      study.filtered = study.all
      panel.open = false
      study.visible = new Set(ribs.filter((_, i) => study.masks[i]?.count))
      study.availableCount = study.visible.size
      panel.hidden = !study.availableCount
      if (!panel.hidden) update()
    },
    reveal(rib) {
      if (study.visible.has(rib)) return
      study.visible.add(rib)
      update()
    },
    restore() {
      if (!study.availableCount || study.visible.size === study.availableCount) return
      study.visible = new Set(ribs.filter((_, i) => study.masks[i].count))
      update()
    },
  }
}
