import { ribs } from './atlas.js'

export const sourceName = { illustration: 'Minh họa', manual: 'Tự khoanh', detector: 'AI' }
const reasons = new Map([
  ['ambiguous_overlap', 'Nhiều xương chồng lấp'],
  ['ambiguous_margin', 'Điểm các ứng viên quá gần nhau'],
  ['insufficient_overlap', 'Chưa đủ giao với mask'],
  ['no_candidate_within_reach', 'Không có xương đủ gần'],
  ['low_association_score', 'Điểm liên kết thấp'],
  ['low_segmentation_confidence', 'Độ tin cậy phân đoạn thấp'],
  ['low_detection_confidence', 'Điểm phát hiện thấp'],
  ['no_rib_masks', 'Không có mask xương'],
  ['outside_target_20_ribs', 'Ngoài 20 xương mục tiêu'],
])
const score = (n) => Number.isFinite(n) && n >= 0 && n <= 1
const format = new Intl.NumberFormat('vi-VN', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 5,
})
const points = (n) => (score(n) ? format.format(n) : '—')

// The server owns association. Never infer an assignment from the first candidate.
export function findings(data) {
  const invalid = () => {
    throw Error('Kết quả phân tích không khớp với phim.')
  }
  const { width, height, sample, detection, associations, original_shape_hw: shape } = data
  if (shape && (shape[0] !== height || shape[1] !== width)) invalid()
  let boxes = data.boxes
  if (associations != null) {
    if (sample || detection !== 'ok' || !Array.isArray(associations) || boxes?.length) invalid()
    boxes = associations.map((a) => {
      if (a.status !== 'assigned' && a.status !== 'undetermined') invalid()
      if (a.status === 'assigned' ? !ribs.includes(a.rib_id) : a.rib_id !== null) invalid()
      if (
        !Array.isArray(a.rib_candidates) ||
        a.rib_candidates.some((c) => !ribs.includes(c.rib_id) || !score(c.score))
      )
        invalid()
      const candidate = a.rib_candidates.find((c) => c.rib_id === a.rib_id)
      if (a.rib_id && !candidate) invalid()
      return {
        xyxy: a.bbox_xyxy,
        score: a.det_score,
        source: 'detector',
        rib: a.rib_id,
        association_status: a.status,
        association_score: candidate?.score ?? null,
        reason: a.reason,
      }
    })
  }
  if (!Array.isArray(boxes) || !['ok', 'illustration', 'unavailable', 'failed'].includes(detection))
    invalid()
  if (sample !== (detection === 'illustration') || (boxes.length && !sample && detection !== 'ok'))
    invalid()
  for (const box of boxes) {
    if (!Array.isArray(box.xyxy) || box.xyxy.length !== 4 || !box.xyxy.every(Number.isFinite))
      invalid()
    const [x, y, r, b] = box.xyxy
    if (
      !(0 <= x && x < r && r <= width && 0 <= y && y < b && b <= height) ||
      (box.rib != null && !ribs.includes(box.rib)) ||
      (sample ? box.source !== 'illustration' : box.source !== 'detector' || !score(box.score)) ||
      (box.association_score != null && !score(box.association_score)) ||
      (box.association_status != null &&
        box.association_status !== (box.rib ? 'assigned' : 'undetermined'))
    )
      invalid()
  }
  return boxes
}

export function evidence(box) {
  if (box.source !== 'detector') return ''
  const scores = 'Phát hiện ' + points(box.score) + ' · Liên kết ' + points(box.association_score)
  if (!box.association_status) return scores + (box.rib ? ' · Gợi ý theo tâm' : '')
  if (box.association_status === 'assigned') return scores
  return scores + ' · ' + (reasons.get(box.reason) || box.reason || 'Chưa đủ căn cứ gán xương')
}
