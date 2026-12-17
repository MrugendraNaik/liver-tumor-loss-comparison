import { useRef, useState } from 'react'
import { AlertCircle, FileUp, Loader2, Stethoscope, Upload, X } from 'lucide-react'
import { api, formatBytes, type Study } from '../api'

interface Props {
  onSubmitted: (study: Study) => void
}

const FIELDS = [
  { name: 'patient_name', label: 'Patient name', placeholder: 'Jordan Aliyev', span: 2 },
  { name: 'patient_id', label: 'Patient ID / MRN', placeholder: 'MRN-004821', span: 1 },
  { name: 'accession', label: 'Accession', placeholder: 'ACC-2026-0142', span: 1 },
  { name: 'patient_sex', label: 'Sex', placeholder: 'F', span: 1 },
  { name: 'patient_age', label: 'Age', placeholder: '58', span: 1 },
  {
    name: 'referring_physician',
    label: 'Referring physician',
    placeholder: 'Dr. Rowan Vance',
    span: 2,
  },
  {
    name: 'study_description',
    label: 'Study description',
    placeholder: 'CT abdomen, portal venous phase',
    span: 2,
  },
] as const

function isNifti(name: string) {
  const lowered = name.toLowerCase()
  return lowered.endsWith('.nii') || lowered.endsWith('.nii.gz')
}

/** Step one of the workflow: the clinician describes the case and drops the scan. */
export default function Intake({ onSubmitted }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const formRef = useRef<HTMLFormElement>(null)

  function accept(candidate: File | undefined | null) {
    if (!candidate) return
    if (!isNifti(candidate.name)) {
      setError(`"${candidate.name}" is not a NIfTI volume. Expected a .nii or .nii.gz file.`)
      return
    }
    setError(null)
    setFile(candidate)
  }

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || busy) return
    setBusy(true)
    setError(null)
    try {
      const form = new FormData(event.currentTarget)
      form.set('file', file)
      const study = await api.submit(form)
      setFile(null)
      formRef.current?.reset()
      onSubmitted(study)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Submission failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto max-w-3xl">
      <header className="mb-6">
        <h1 className="flex items-center gap-2 text-xl font-semibold text-slate-900">
          <Stethoscope className="h-5 w-5 text-sky-600" />
          New study
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          Enter the patient details, attach the abdominal CT volume, and the 5-fold ensemble will
          segment the liver and any lesions.
        </p>
      </header>

      <form ref={formRef} onSubmit={handleSubmit} className="space-y-5">
        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 text-sm font-semibold text-slate-900">Patient &amp; study</h2>
          <div className="grid grid-cols-2 gap-4">
            {FIELDS.map((field) => (
              <label
                key={field.name}
                className={field.span === 2 ? 'col-span-2 block' : 'col-span-1 block'}
              >
                <span className="mb-1 block text-xs font-medium text-slate-600">{field.label}</span>
                <input
                  name={field.name}
                  placeholder={field.placeholder}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-sky-500 focus:ring-2 focus:ring-sky-500/20 focus:outline-none"
                />
              </label>
            ))}
            <label className="col-span-2 block">
              <span className="mb-1 block text-xs font-medium text-slate-600">
                Clinical notes / indication
              </span>
              <textarea
                name="clinical_notes"
                rows={3}
                placeholder="Known colorectal primary, restaging. Compare with prior 12 Jan."
                className="w-full resize-y rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-sky-500 focus:ring-2 focus:ring-sky-500/20 focus:outline-none"
              />
            </label>
          </div>
        </section>

        <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 text-sm font-semibold text-slate-900">CT volume</h2>

          {file ? (
            <div className="flex items-center gap-3 rounded-lg border border-sky-200 bg-sky-50 px-4 py-3">
              <FileUp className="h-5 w-5 shrink-0 text-sky-600" />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium text-slate-900">{file.name}</p>
                <p className="text-xs text-slate-500">{formatBytes(file.size)}</p>
              </div>
              <button
                type="button"
                onClick={() => setFile(null)}
                className="rounded-md p-1 text-slate-400 hover:bg-white hover:text-slate-700"
                aria-label="Remove file"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <div
              onDragOver={(event) => {
                event.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault()
                setDragging(false)
                accept(event.dataTransfer.files?.[0])
              }}
              onClick={() => inputRef.current?.click()}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-10 text-center transition ${
                dragging
                  ? 'border-sky-500 bg-sky-50'
                  : 'border-slate-300 bg-slate-50 hover:border-sky-400 hover:bg-sky-50/50'
              }`}
            >
              <Upload className="mb-2 h-7 w-7 text-slate-400" />
              <p className="text-sm font-medium text-slate-700">
                Drop the NIfTI volume here, or click to browse
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Accepts .nii and .nii.gz — the axial CT series, up to 1 GiB
              </p>
            </div>
          )}
          <input
            ref={inputRef}
            type="file"
            accept=".nii,.nii.gz,application/gzip"
            className="hidden"
            onChange={(event) => accept(event.target.files?.[0])}
          />
        </section>

        {error && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <div className="flex items-center justify-between gap-4">
          <p className="text-xs text-slate-500">
            Decision support only. Results require verification by a qualified radiologist.
          </p>
          <button
            type="submit"
            disabled={!file || busy}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-sky-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Stethoscope className="h-4 w-4" />
            )}
            {busy ? 'Uploading…' : 'Run analysis'}
          </button>
        </div>
      </form>
    </div>
  )
}
