import { $, number } from './film.js'

async function requestJson(path, options) {
  const res = await fetch(path, options).catch(() => {
    throw Error('Kiểm tra kết nối đến máy chủ RibMap-X và thử lại.')
  })
  const data = await res.json().catch(() => {
    throw Error(
      res.ok ? 'Phản hồi từ máy chủ không đúng định dạng.' : `Máy chủ trả lỗi HTTP ${res.status}.`,
    )
  })
  if (!res.ok)
    throw Error(
      typeof data?.error === 'string' ? data.error : `Máy chủ trả lỗi HTTP ${res.status}.`,
    )
  if (!data || typeof data !== 'object' || Array.isArray(data))
    throw Error('Phản hồi từ máy chủ không đúng định dạng.')
  return data
}

export async function requestFilm(file, reference) {
  const task = reference ? 'reference' : 'analyze'
  if (file?.size > 32 * 1024 * 1024) throw Error('Chọn tệp tối đa 32 MB.')
  const path = file?.handle ? '/api/pacs/' + task : file ? '/api/' + task : '/api/sample'
  return requestJson(
    path,
    file
      ? {
          method: 'POST',
          headers: {
            'Content-Type': file.handle ? 'application/json' : 'application/octet-stream',
          },
          body: file.handle ? JSON.stringify({ handle: file.handle }) : file,
        }
      : {},
  )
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
        const data = await requestJson('/api/pacs/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: $('pacs-query').value.trim() }),
        })
        if (rev !== generation) return
        if (!Array.isArray(data.results)) throw Error('Danh sách phim không đúng định dạng.')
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
        if (rev === generation) $('pacs-state').textContent = error.message
      } finally {
        if (rev === generation) $('pacs-search').disabled = false
      }
    }
    dialog('library', prior ? 'Đối chiếu phim trước' : 'Mở phim')
  }
}
