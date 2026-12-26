import { $, number } from './film.js'
import { distance, reading } from './measurement.js'
import { evidence, sourceName } from './findings.js'

export const decisions = { accepted: 'Đã xác nhận', rejected: 'Đã bác bỏ', pending: 'Chưa duyệt' }
const fields = {
  indication: 'Chỉ định',
  technique: 'Kỹ thuật và hạn chế',
  comparison: 'Đối chiếu phim trước',
  findings: 'Mô tả',
  impression: 'Kết luận',
}
const disclaimer =
  'DRAFT — NOT FOR CLINICAL USE, SIGNATURE, FILING, OR SUBMISSION. Populate only from verified authorized source records. Qualified review and sign-off are required.'

function element(tag, text) {
  const el = document.createElement(tag)
  el.textContent = text
  return el
}
function region(study, i) {
  const box = study.data.boxes[i]
  return [
    'Vùng ' + number(i),
    sourceName[box.source],
    box.rib || 'Chưa xác định xương',
    evidence(box),
    decisions[study.reviews[i].decision],
  ]
    .filter(Boolean)
    .join(' · ')
}

export function summary(study) {
  return {
    reviews: study.reviews.map((item, i) => ({
      box_index: i,
      source: study.data.boxes[i].source,
      ...item,
    })),
    calibration: study.calibration,
    measurements: study.lines.map((line) => distance(line, study.calibration)),
    draft: {
      status: 'DRAFT_NOT_FOR_CLINICAL_USE',
      warning: disclaimer,
      fields: Object.fromEntries(
        Object.entries(study.draft).map(([k, v]) => [k, v.trim() ? v : null]),
      ),
    },
    window: study.tone
      ? {
          kind: study.tone.setting.kind,
          center: study.tone.setting.center,
          width: study.tone.setting.width,
          preset: study.tone.setting.name ?? null,
        }
      : null,
  }
}

function field(text, obj, key, lines = 2) {
  const label = element('label', text)
  const input = element('textarea', '')
  input.rows = lines
  input.value = obj[key]
  input.maxLength = lines === 1 ? 280 : 5000
  input.autocomplete = 'off'
  input.spellcheck = false
  input.oninput = () => {
    obj[key] = input.value
  }
  label.append(input)
  return label
}
export function renderNotes(study) {
  if ($('draft-editor').hidden) return
  const regions = $('draft-regions')
  regions.replaceChildren()
  if (study.data.boxes.length) regions.append(element('h3', 'Ghi chú theo vùng'))
  study.reviews.forEach((row, i) => regions.append(field(region(study, i), row, 'note', 1)))
  if (study.lines.length) {
    regions.append(element('h3', 'Số đo'))
    study.lines.forEach((line, i) =>
      regions.append(element('p', number(i) + ' · ' + reading(line, study.calibration))),
    )
    regions.append(element('small', study.calibration?.source || 'Chưa hiệu chuẩn'))
  }
}
export function toggleDraft(study, open) {
  $('draft-editor').hidden = !open
  $('regions').hidden = $('map').hidden = $('draft-open').hidden = open
  $('print').hidden = !open
  $('draft-fields').replaceChildren()
  $('draft-regions').replaceChildren()
  $('printout').replaceChildren()
  if (open) {
    if (document.body.classList.contains('focus')) $('expand').click()
    for (const [key, text] of Object.entries(fields)) {
      $('draft-fields').append(field(text, study.draft, key, key === 'findings' ? 4 : 2))
    }
    renderNotes(study)
    document.querySelector('aside').scrollTop = 0
    if (matchMedia('(max-width:900px)').matches) $('draft-editor').scrollIntoView()
  }
}
function analysisStatus(d) {
  const status = {
    ok: 'đã chạy',
    unavailable: 'chưa chạy',
    failed: 'thất bại',
    illustration: 'minh họa, không chạy detector',
  }
  const lines = [
    ['Phân đoạn', d.segmentation_model, status[d.segmentation], d.seg_error_code],
    ['Phát hiện gãy', d.detection_model, status[d.detection], d.det_error_code,
      d.score_threshold != null ? 'ngưỡng ' + d.score_threshold.toFixed(5) : null],
  ]
  const result = lines.map((row) => row.filter(Boolean).join(' · '))
  if (d.detection === 'ok' && !d.associations?.length)
    result.push('Không có vùng AI vượt ngưỡng. Không loại trừ gãy xương.')
  if (!d.view) result.push('Chưa xác định tư thế. Kiểm tra lại hướng phim.')
  return result.map((text) => element('p', text))
}

export function printDraft(study) {
  const target = $('printout')
  const d = study.data
  target.replaceChildren(
    element('h1', 'RibMap-X · Báo cáo nháp'),
    element('strong', 'Nghiên cứu · Chưa duyệt · Không dùng để chẩn đoán'),
    ...analysisStatus(d),
    element(
      'p',
      [d.sample ? 'Phim mẫu' : 'X-quang ngực', d.format, d.view, d.width + ' × ' + d.height + ' px']
        .filter(Boolean)
        .join(' · '),
    ),
  )
  for (const [k, name] of Object.entries(fields)) {
    target.append(element('h2', name), element('p', study.draft[k].trim() || 'Chưa nhập'))
  }
  if (d.boxes.length) target.append(element('h2', 'Vùng đánh dấu và trạng thái duyệt'))
  study.reviews.forEach((row, i) =>
    target.append(element('p', [region(study, i), row.note].filter(Boolean).join('\n'))),
  )
  if (study.lines.length) {
    target.append(element('h2', 'Số đo · ' + (study.calibration?.source || 'Chưa hiệu chuẩn')))
    study.lines.forEach((line, i) =>
      target.append(element('p', number(i) + ' · ' + reading(line, study.calibration))),
    )
  }
  target.append(element('small', disclaimer))
  window.addEventListener('afterprint', () => target.replaceChildren(), { once: true })
  window.print()
}
