/** Typed wrapper around the FastAPI backend. */

export type StudyStatus = 'queued' | 'running' | 'complete' | 'failed'

export interface Lesion {
  id: number
  volume_ml: number
  long_axis_mm: number
  short_axis_mm: number
  centroid_voxel: [number, number, number]
  slice_range: [number, number]
  largest_slice: number
  location: string
}

export interface Findings {
  liver_parenchyma_ml: number
  tumor_volume_ml: number
  total_liver_ml: number
  tumor_burden_pct: number
  lesion_count: number
  largest_lesion_ml: number
  largest_lesion_long_axis_mm: number
  tumor_detected: boolean
  severity: 'none' | 'low' | 'moderate' | 'high'
  severity_rationale: string
  voxel_volume_mm3: number
  lesions: Lesion[]
  tumor_slice_indices: number[]
  liver_slice_indices: number[]
}

export interface ModelInfo {
  architecture?: string
  folds_used?: string[]
  fold_agreement?: { liver: number | null; tumor: number | null }
  mean_confidence?: { liver: number | null; tumor: number | null }
  per_fold?: { fold: string; mean_dice: number | null; tumor_voxels: number; liver_voxels: number }[]
  device_name?: string
  duration_s?: number
  inference_mode?: string
  kfold_summary?: string
  traceback?: string
}

export interface Study {
  study_id: string
  created_at: string
  updated_at: string
  status: StudyStatus
  progress: number
  stage: string
  error: string | null
  patient_id: string
  patient_name: string
  patient_sex: string
  patient_age: string
  accession: string
  referring_physician: string
  clinical_notes: string
  study_description: string
  source_filename: string
  source_bytes: number
  shape: number[]
  spacing_mm: number[]
  slice_count: number
  findings: Findings | null
  model_info: ModelInfo
  warnings: string[]
}

export interface WindowPreset {
  label: string
  center: number
  width: number
}

export interface ModelDescription {
  device: string
  device_name: string
  folds: { name: string; index: number; mean_dice: number | null; liver_dice: number | null; checkpoint: string }[]
  architecture: Record<string, unknown>
  cross_validation: {
    folds: number
    mean_dice: number | null
    std_dice: number | null
    liver_mean_dice: number | null
    liver_std_dice: number | null
    best_fold: string | null
    metric: string | null
  }
  preprocessing: {
    target_spacing_mm: number[]
    hu_window: number[]
    inference_mode: string
    roi_size: number[]
    overlap: number
  }
  window_presets: Record<string, WindowPreset>
  classes: { value: number; label: string; color: [number, number, number] | null }[]
}

export interface CurvePayload {
  labels: Record<string, string>
  folds: { fold: string; epochs: number; series: Record<string, (number | null)[]> }[]
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
      }
    } catch {
      /* the body was not JSON; the status line is the best we have */
    }
    throw new Error(detail)
  }
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

export const api = {
  model: () => request<ModelDescription>('/api/model'),
  curves: () => request<CurvePayload>('/api/model/curves'),
  listStudies: () => request<Study[]>('/api/studies'),
  getStudy: (id: string) => request<Study>(`/api/studies/${id}`),
  deleteStudy: (id: string) => request<void>(`/api/studies/${id}`, { method: 'DELETE' }),
  submit: (form: FormData) => request<Study>('/api/studies', { method: 'POST', body: form }),

  sliceUrl: (id: string, index: number, center: number, width: number) =>
    `/api/studies/${id}/slice/${index}/image.png?wc=${center}&ww=${width}`,
  maskUrl: (id: string, index: number) => `/api/studies/${id}/slice/${index}/mask.png`,
  reportUrl: (id: string) => `/api/studies/${id}/report.pdf`,
  maskDownloadUrl: (id: string) => `/api/studies/${id}/mask.nii.gz`,
}

export const SEVERITY_STYLES: Record<
  Findings['severity'],
  { label: string; chip: string; dot: string }
> = {
  none: {
    label: 'No tumour detected',
    chip: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
    dot: 'bg-emerald-500',
  },
  low: {
    label: 'Low burden',
    chip: 'bg-cyan-50 text-cyan-700 ring-cyan-600/20',
    dot: 'bg-cyan-500',
  },
  moderate: {
    label: 'Moderate burden',
    chip: 'bg-amber-50 text-amber-700 ring-amber-600/20',
    dot: 'bg-amber-500',
  },
  high: {
    label: 'High burden',
    chip: 'bg-red-50 text-red-700 ring-red-600/20',
    dot: 'bg-red-500',
  },
}

export function formatBytes(bytes: number): string {
  if (!bytes) return '—'
  const units = ['B', 'KB', 'MB', 'GB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(value < 10 && unit > 0 ? 1 : 0)} ${units[unit]}`
}

export function formatDate(iso: string): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function percent(value: number | null | undefined): string {
  return typeof value === 'number' ? `${(value * 100).toFixed(1)}%` : '—'
}
