import { $, number } from './film.js'

export async function requestFilm(file, reference) {
  const task = reference ? 'reference' : 'analyze'
  if (file?.size > 32 * 1024 * 1024) throw Error('Chọn tệp tối đa 32 MB.')
  const path = file?.handle ? '/api/pacs/' + task : file ? '/api/' + task : '/api/sample'
  const res = await fetch(
    path,
    file
      ? {
          method: 'POST',
          headers: { 'Content-Type': file.handle ? 'application/json' : 'application/octet-stream' },
          body: file.handle ? JSON.stringify({ handle: file.handle }) : file,
        }
      : {},
  )
  const data = await res.json()
  if (!res.ok) throw Error(data.error || 'Không mở được phim.')
  return data
}

export function library(dialog, choose) {
  let generation = 0
  const reset = () => {
    generation++
    $('pacs-query').value = ''
    $('pacs-state').textContent = ''
    $('matches').replaceChildren()
    $('pacs-search').disabled = false
  }
  $('sheet').addEventListener('close', () => {
    if (!$('sheet').open) reset()
  })
  for (const id of ['file', 'prior-file']) {
    $(id).onchange = (e) => {
      const file = e.target.files[0]
      e.target.value = ''
      if (file) choose(file, id === 'prior-file')
    }
  }
  return (prior, pacs) => {
    if (!pacs && !prior) return $('file').click()
    reset()
    $('match-note').hidden = !prior
    $('local-open').onclick = () => {
      $('sheet').close()
      $(prior ? 'prior-file' : 'file').click()
    }
    $('pacs-form').hidden = !pacs
    $('pacs-form').onsubmit = async (e) => {
      e.preventDefault()
      const rev = ++generation
      $('pacs-search').disabled = true
      $('matches').replaceChildren()
      $('pacs-state').textContent = 'Đang tìm trên PACS…'
      try {
        const res = await fetch('/api/pacs/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: $('pacs-query').value.trim() }),
        })
        const data = await res.json()
        if (rev !== generation) return
        if (!res.ok) throw Error(data.error)
        $('pacs-state').textContent = data.results.length
          ? 'Chọn ảnh ngực thẳng PA hoặc AP.'
          : 'Không tìm thấy ảnh DX hoặc CR phù hợp.'
        data.results.forEach((row, i) => {
          const b = document.createElement('button')
          b.className = 'option'
          b.textContent = [
            row.modality,
            row.view || 'Chưa rõ tư thế',
            row.series ? 'Series ' + row.series : '',
            'Ảnh ' + (row.number || number(i)),
          ]
            .filter(Boolean)
            .join(' · ')
          b.onclick = () => {
            $('sheet').close()
            choose({ handle: row.handle }, prior)
          }
          $('matches').append(b)
        })
      } catch (error) {
        if (rev === generation)
          $('pacs-state').textContent =
            error instanceof TypeError ? 'Kiểm tra máy chủ cục bộ.' : error.message
      } finally {
        if (rev === generation) $('pacs-search').disabled = false
      }
    }
    dialog('library', prior ? 'Đối chiếu phim trước' : 'Mở phim')
  }
}
