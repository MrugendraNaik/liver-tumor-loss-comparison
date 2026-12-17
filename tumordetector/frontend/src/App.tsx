import { useCallback, useEffect, useRef, useState } from 'react'
import { Activity, CheckCircle2, CircleDot, Loader2, Plus, ScanLine, XCircle } from 'lucide-react'
import Intake from './views/Intake'
import StudyView from './views/StudyView'
import ModelPanel from './views/ModelPanel'
import { api, formatDate, type ModelDescription, type Study } from './api'

type Route = { name: 'intake' } | { name: 'study'; id: string } | { name: 'model' }

const STATUS_ICON = {
  queued: <CircleDot className="h-3.5 w-3.5 text-slate-400" />,
  running: <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-600" />,
  complete: <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />,
  failed: <XCircle className="h-3.5 w-3.5 text-red-500" />,
} as const

export default function App() {
  const [route, setRoute] = useState<Route>({ name: 'intake' })
  const [studies, setStudies] = useState<Study[]>([])
  const [model, setModel] = useState<ModelDescription | null>(null)
  const [connectionError, setConnectionError] = useState<string | null>(null)
  const pollRef = useRef<number | null>(null)

  const refresh = useCallback(async () => {
    try {
      const list = await api.listStudies()
      setStudies(list)
      setConnectionError(null)
      return list
    } catch (cause) {
      setConnectionError(cause instanceof Error ? cause.message : 'Cannot reach the server')
      return [] as Study[]
    }
  }, [])

  useEffect(() => {
    api
      .model()
      .then(setModel)
      .catch(() => setModel(null))
    refresh()
  }, [refresh])

  // Poll only while something is actually in flight, so an idle worklist does
  // not sit and hammer the API.
  useEffect(() => {
    const busy = studies.some((study) => study.status === 'queued' || study.status === 'running')
    if (!busy) {
      if (pollRef.current) window.clearInterval(pollRef.current)
      pollRef.current = null
      return
    }
    if (pollRef.current) return
    pollRef.current = window.setInterval(refresh, 1500)
    return () => {
      if (pollRef.current) window.clearInterval(pollRef.current)
      pollRef.current = null
    }
  }, [studies, refresh])

  async function handleDelete(id: string) {
    if (!window.confirm('Delete this study and its stored volume? This cannot be undone.')) return
    try {
      await api.deleteStudy(id)
    } catch {
      /* the refresh below reflects whatever actually happened */
    }
    const list = await refresh()
    if (route.name === 'study' && route.id === id) {
      setRoute(list.length ? { name: 'study', id: list[0].study_id } : { name: 'intake' })
    }
  }

  const active = route.name === 'study' ? studies.find((s) => s.study_id === route.id) : undefined

  return (
    <div className="flex h-full">
      <aside className="flex w-72 shrink-0 flex-col border-r border-slate-200 bg-white">
        <div className="flex items-center gap-2 border-b border-slate-200 px-4 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900">
            <ScanLine className="h-4 w-4 text-sky-400" />
          </div>
          <div className="min-w-0">
            <p className="text-sm font-semibold text-slate-900">TumorDetector</p>
            <p className="truncate text-[11px] text-slate-500">
              {model ? `${model.cross_validation.folds}-fold ensemble` : 'connecting…'}
            </p>
          </div>
        </div>

        <div className="space-y-2 px-3 py-3">
          <button
            onClick={() => setRoute({ name: 'intake' })}
            className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition ${
              route.name === 'intake'
                ? 'bg-sky-600 text-white shadow-sm'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            <Plus className="h-4 w-4" /> New study
          </button>
          <button
            onClick={() => setRoute({ name: 'model' })}
            className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition ${
              route.name === 'model' ? 'bg-slate-900 text-white' : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            <Activity className="h-4 w-4" /> Model performance
          </button>
        </div>

        <div className="px-4 pt-1 pb-2 text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
          Worklist ({studies.length})
        </div>
        <nav className="flex-1 space-y-0.5 overflow-y-auto px-2 pb-3">
          {studies.length === 0 && (
            <p className="px-3 py-6 text-center text-xs text-slate-400">
              No studies yet. Submit a scan to get started.
            </p>
          )}
          {studies.map((study) => (
            <button
              key={study.study_id}
              onClick={() => setRoute({ name: 'study', id: study.study_id })}
              className={`w-full rounded-lg px-3 py-2 text-left transition ${
                route.name === 'study' && route.id === study.study_id
                  ? 'bg-sky-50 ring-1 ring-sky-200'
                  : 'hover:bg-slate-50'
              }`}
            >
              <div className="flex items-center gap-1.5">
                {STATUS_ICON[study.status]}
                <span className="truncate text-sm font-medium text-slate-900">
                  {study.patient_name || study.patient_id || study.study_id}
                </span>
              </div>
              <div className="mt-0.5 truncate pl-5 text-[11px] text-slate-500">
                {study.status === 'complete' && study.findings
                  ? `${study.findings.lesion_count} lesion${
                      study.findings.lesion_count === 1 ? '' : 's'
                    } · ${study.findings.tumor_burden_pct.toFixed(2)}% burden`
                  : study.status === 'failed'
                    ? 'Analysis failed'
                    : study.stage}
              </div>
              <div className="pl-5 text-[10px] text-slate-400">{formatDate(study.created_at)}</div>
            </button>
          ))}
        </nav>

        <div className="border-t border-slate-200 px-4 py-3">
          <p className="text-[10px] leading-relaxed text-slate-400">
            Research and decision support only. Not a diagnostic device.
          </p>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto">
        {connectionError && (
          <div className="border-b border-red-200 bg-red-50 px-6 py-2 text-xs text-red-700">
            Cannot reach the analysis server — {connectionError}
          </div>
        )}
        <div className="px-6 py-6">
          {route.name === 'intake' && (
            <Intake
              onSubmitted={(study) => {
                setStudies((current) => [study, ...current])
                setRoute({ name: 'study', id: study.study_id })
              }}
            />
          )}
          {route.name === 'model' && <ModelPanel model={model} />}
          {route.name === 'study' &&
            (active ? (
              <StudyView study={active} model={model} onDelete={handleDelete} />
            ) : (
              <p className="text-sm text-slate-500">This study is no longer available.</p>
            ))}
        </div>
      </main>
    </div>
  )
}
