import {
  AlertTriangle,
  Cpu,
  Download,
  FileText,
  Info,
  Loader2,
  Trash2,
  XCircle,
} from 'lucide-react'
import Viewer from '../components/Viewer'
import {
  api,
  formatDate,
  percent,
  SEVERITY_STYLES,
  type ModelDescription,
  type Study,
} from '../api'

interface Props {
  study: Study
  model: ModelDescription | null
  onDelete: (id: string) => void
}

function Metric({
  value,
  unit,
  label,
  tone = 'default',
}: {
  value: string
  unit?: string
  label: string
  tone?: 'default' | 'tumor'
}) {
  return (
    <div className="px-4 py-3">
      <div
        className={`text-2xl leading-none font-semibold tabular ${
          tone === 'tumor' ? 'text-rose-600' : 'text-slate-900'
        }`}
      >
        {value}
        {unit && <span className="ml-1 text-sm font-medium text-slate-400">{unit}</span>}
      </div>
      <div className="mt-1.5 text-[11px] font-medium tracking-wide text-slate-500 uppercase">
        {label}
      </div>
    </div>
  )
}

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 border-b border-slate-100 py-1.5 last:border-0">
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="text-right text-xs font-medium text-slate-900">{value}</dd>
    </div>
  )
}

/** Progress and failure states while the worker is busy. */
function Pending({ study }: { study: Study }) {
  if (study.status === 'failed') {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50 p-6">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-red-800">
          <XCircle className="h-4 w-4" /> Analysis failed
        </h2>
        <p className="mt-2 text-sm text-red-700">{study.error}</p>
        {study.model_info?.traceback && (
          <pre className="mt-3 max-h-56 overflow-auto rounded-lg bg-red-100/70 p-3 text-[11px] leading-relaxed text-red-900">
            {study.model_info.traceback}
          </pre>
        )}
      </div>
    )
  }
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-8 text-center shadow-sm">
      <Loader2 className="mx-auto h-7 w-7 animate-spin text-sky-600" />
      <p className="mt-3 text-sm font-medium text-slate-900">{study.stage}</p>
      <div className="mx-auto mt-4 h-1.5 w-full max-w-sm overflow-hidden rounded-full bg-slate-200">
        <div
          className="h-full rounded-full bg-sky-600 transition-[width] duration-500"
          style={{ width: `${Math.round(study.progress * 100)}%` }}
        />
      </div>
      <p className="mt-2 text-xs text-slate-500 tabular">
        {Math.round(study.progress * 100)}% · running all five folds
      </p>
    </div>
  )
}

export default function StudyView({ study, model, onDelete }: Props) {
  const findings = study.findings
  const info = study.model_info ?? {}
  const severity = findings ? SEVERITY_STYLES[findings.severity] : null

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0">
          <h1 className="truncate text-xl font-semibold text-slate-900">
            {study.patient_name || 'Unnamed patient'}
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            {[
              study.patient_id && `ID ${study.patient_id}`,
              study.patient_sex &&
                study.patient_age &&
                `${study.patient_sex} · ${study.patient_age}`,
              study.accession && `Acc ${study.accession}`,
              formatDate(study.created_at),
            ]
              .filter(Boolean)
              .join('  ·  ')}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {study.status === 'complete' && (
            <>
              <a
                href={api.reportUrl(study.study_id)}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white shadow-sm hover:bg-slate-800"
              >
                <FileText className="h-4 w-4" /> PDF report
              </a>
              <a
                href={api.maskDownloadUrl(study.study_id)}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
                title="Download the label map for ITK-SNAP or 3D Slicer"
              >
                <Download className="h-4 w-4" /> Mask
              </a>
            </>
          )}
          <button
            onClick={() => onDelete(study.study_id)}
            className="rounded-lg border border-slate-300 bg-white p-2 text-slate-500 hover:bg-red-50 hover:text-red-600"
            aria-label="Delete study"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      {study.status !== 'complete' ? (
        <Pending study={study} />
      ) : (
        <>
          {findings && severity && (
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
              <div className="flex flex-wrap items-center gap-3 border-b border-slate-100 px-4 py-3">
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ring-1 ring-inset ${severity.chip}`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${severity.dot}`} />
                  {findings.tumor_detected ? 'Tumour detected' : 'No tumour detected'}
                </span>
                <span className="text-xs text-slate-500">{findings.severity_rationale}</span>
              </div>
              <div className="grid grid-cols-2 divide-x divide-slate-100 sm:grid-cols-4">
                <Metric
                  value={findings.total_liver_ml.toLocaleString(undefined, {
                    maximumFractionDigits: 0,
                  })}
                  unit="mL"
                  label="Total liver volume"
                />
                <Metric
                  value={findings.tumor_volume_ml.toFixed(2)}
                  unit="mL"
                  label="Tumour volume"
                  tone="tumor"
                />
                <Metric
                  value={findings.tumor_burden_pct.toFixed(2)}
                  unit="%"
                  label="Tumour burden"
                  tone="tumor"
                />
                <Metric value={String(findings.lesion_count)} label="Lesions" />
              </div>
            </div>
          )}

          {!!study.warnings?.length && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <ul className="space-y-1 text-xs text-amber-800">
                {study.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_320px]">
            <div className="space-y-5">
              <Viewer
                studyId={study.study_id}
                sliceCount={study.slice_count}
                findings={findings}
                presets={model?.window_presets ?? {}}
              />

              {!!findings?.lesions?.length && (
                <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
                  <h2 className="border-b border-slate-100 px-4 py-3 text-sm font-semibold text-slate-900">
                    Lesion inventory
                  </h2>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-50 text-slate-500">
                        <tr>
                          <th className="px-4 py-2 font-medium">#</th>
                          <th className="px-4 py-2 text-right font-medium">Volume (mL)</th>
                          <th className="px-4 py-2 text-right font-medium">Long axis (mm)</th>
                          <th className="px-4 py-2 text-right font-medium">Short axis (mm)</th>
                          <th className="px-4 py-2 text-right font-medium">Slices</th>
                          <th className="px-4 py-2 font-medium">Approx. location</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {findings.lesions.map((lesion) => (
                          <tr key={lesion.id} className="hover:bg-slate-50">
                            <td className="px-4 py-2 font-semibold text-rose-600">{lesion.id}</td>
                            <td className="px-4 py-2 text-right tabular">
                              {lesion.volume_ml.toFixed(2)}
                            </td>
                            <td className="px-4 py-2 text-right tabular">
                              {lesion.long_axis_mm.toFixed(1)}
                            </td>
                            <td className="px-4 py-2 text-right tabular">
                              {lesion.short_axis_mm.toFixed(1)}
                            </td>
                            <td className="px-4 py-2 text-right tabular text-slate-500">
                              {lesion.slice_range[0]}–{lesion.slice_range[1]}
                            </td>
                            <td className="px-4 py-2 text-slate-600">{lesion.location}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>

            <div className="space-y-5">
              <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h2 className="mb-3 flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                  <Cpu className="h-4 w-4 text-slate-400" /> Model confidence
                </h2>
                <dl>
                  <Row
                    label="Inter-fold agreement (liver)"
                    value={percent(info.fold_agreement?.liver)}
                  />
                  <Row
                    label="Inter-fold agreement (tumour)"
                    value={percent(info.fold_agreement?.tumor)}
                  />
                  <Row label="Mean confidence (liver)" value={percent(info.mean_confidence?.liver)} />
                  <Row
                    label="Mean confidence (tumour)"
                    value={percent(info.mean_confidence?.tumor)}
                  />
                </dl>
                <p className="mt-3 flex gap-1.5 text-[11px] leading-relaxed text-slate-500">
                  <Info className="mt-0.5 h-3 w-3 shrink-0" />
                  Agreement is the mean pairwise Dice between the five independently trained folds.
                  High agreement means the boundary is stable; low agreement marks it as uncertain.
                </p>
              </section>

              {!!info.per_fold?.length && (
                <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <h2 className="mb-3 text-sm font-semibold text-slate-900">Per-fold prediction</h2>
                  <table className="w-full text-xs">
                    <thead className="text-slate-500">
                      <tr>
                        <th className="pb-1.5 text-left font-medium">Fold</th>
                        <th className="pb-1.5 text-right font-medium">CV tumour DSC</th>
                        <th className="pb-1.5 text-right font-medium">Tumour vox.</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {info.per_fold.map((fold) => (
                        <tr key={fold.fold}>
                          <td className="py-1.5 text-slate-700">{fold.fold.replace('_', ' ')}</td>
                          <td className="py-1.5 text-right tabular text-slate-600">
                            {fold.mean_dice?.toFixed(4) ?? '—'}
                          </td>
                          <td className="py-1.5 text-right tabular text-slate-600">
                            {fold.tumor_voxels.toLocaleString()}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              )}

              <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <h2 className="mb-3 text-sm font-semibold text-slate-900">Acquisition</h2>
                <dl>
                  <Row
                    label="Source file"
                    value={<span className="break-all">{study.source_filename}</span>}
                  />
                  <Row label="Volume" value={study.shape.join(' × ')} />
                  <Row
                    label="Voxel spacing"
                    value={`${study.spacing_mm.map((s) => s.toFixed(2)).join(' × ')} mm`}
                  />
                  <Row label="Inference" value={info.inference_mode ?? '—'} />
                  <Row label="Compute" value={`${info.duration_s ?? '—'} s`} />
                  <Row
                    label="Device"
                    value={<span className="break-all">{info.device_name ?? '—'}</span>}
                  />
                </dl>
              </section>

              {study.clinical_notes && (
                <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                  <h2 className="mb-2 text-sm font-semibold text-slate-900">Clinical notes</h2>
                  <p className="text-xs leading-relaxed whitespace-pre-wrap text-slate-600">
                    {study.clinical_notes}
                  </p>
                </section>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
