import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Contrast, Crosshair, Eye, EyeOff, Layers } from 'lucide-react'
import { api, type Findings, type WindowPreset } from '../api'

interface Props {
  studyId: string
  sliceCount: number
  findings: Findings | null
  presets: Record<string, WindowPreset>
}

/**
 * Axial slice viewer.
 *
 * The CT and the mask arrive as two separate PNGs stacked with CSS rather than
 * composited on a canvas. Overlay opacity and visibility then cost nothing --
 * they never touch the network -- and only a window/level change refetches.
 */
export default function Viewer({ studyId, sliceCount, findings, presets }: Props) {
  const initialSlice = useMemo(() => {
    if (findings?.lesions?.length) return findings.lesions[0].largest_slice
    const tumour = findings?.tumor_slice_indices ?? []
    if (tumour.length) return tumour[Math.floor(tumour.length / 2)]
    const liver = findings?.liver_slice_indices ?? []
    if (liver.length) return liver[Math.floor(liver.length / 2)]
    return Math.floor(sliceCount / 2)
  }, [findings, sliceCount])

  const [slice, setSlice] = useState(initialSlice)
  const [presetKey, setPresetKey] = useState('abdomen')
  const [center, setCenter] = useState(presets.abdomen?.center ?? 50)
  const [width, setWidth] = useState(presets.abdomen?.width ?? 400)
  const [showOverlay, setShowOverlay] = useState(true)
  const [opacity, setOpacity] = useState(0.45)
  const frameRef = useRef<HTMLDivElement>(null)

  useEffect(() => setSlice(initialSlice), [initialSlice])

  // The window sliders move continuously but every distinct value is a server
  // render, so the committed value trails the control by a short debounce.
  const [committedWindow, setCommittedWindow] = useState({ center, width })
  useEffect(() => {
    const timer = setTimeout(() => setCommittedWindow({ center, width }), 120)
    return () => clearTimeout(timer)
  }, [center, width])

  const ctUrl = api.sliceUrl(studyId, slice, committedWindow.center, committedWindow.width)
  const maskUrl = api.maskUrl(studyId, slice)

  // Warm the neighbouring slices so scrubbing does not flash.
  useEffect(() => {
    for (const offset of [-2, -1, 1, 2]) {
      const neighbour = slice + offset
      if (neighbour < 0 || neighbour >= sliceCount) continue
      new Image().src = api.sliceUrl(
        studyId,
        neighbour,
        committedWindow.center,
        committedWindow.width,
      )
      new Image().src = api.maskUrl(studyId, neighbour)
    }
  }, [slice, sliceCount, studyId, committedWindow])

  const step = useCallback(
    (delta: number) =>
      setSlice((current) => Math.min(Math.max(current + delta, 0), sliceCount - 1)),
    [sliceCount],
  )

  useEffect(() => {
    const node = frameRef.current
    if (!node) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      step(event.deltaY > 0 ? 1 : -1)
    }
    node.addEventListener('wheel', onWheel, { passive: false })
    return () => node.removeEventListener('wheel', onWheel)
  }, [step])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return
      if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') step(-1)
      if (event.key === 'ArrowDown' || event.key === 'ArrowRight') step(1)
      if (event.key === 'PageUp') step(-10)
      if (event.key === 'PageDown') step(10)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [step])

  function applyPreset(key: string) {
    const preset = presets[key]
    if (!preset) return
    setPresetKey(key)
    setCenter(preset.center)
    setWidth(preset.width)
  }

  const tumourSlices = useMemo(
    () => new Set(findings?.tumor_slice_indices ?? []),
    [findings],
  )
  const liverSlices = useMemo(() => new Set(findings?.liver_slice_indices ?? []), [findings])

  return (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 px-3 py-2">
        <span className="mr-1 flex items-center gap-1.5 text-xs font-medium text-slate-400">
          <Layers className="h-3.5 w-3.5" /> Axial
        </span>
        {Object.entries(presets).map(([key, preset]) => (
          <button
            key={key}
            onClick={() => applyPreset(key)}
            className={`rounded-md px-2 py-1 text-xs font-medium transition ${
              presetKey === key
                ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40'
                : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
            }`}
          >
            {preset.label}
          </button>
        ))}
        <div className="ml-auto flex items-center gap-2">
          <button
            onClick={() => setShowOverlay((value) => !value)}
            className="flex items-center gap-1.5 rounded-md px-2 py-1 text-xs font-medium text-slate-300 hover:bg-slate-800"
            title="Toggle segmentation overlay"
          >
            {showOverlay ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Overlay
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(event) => setOpacity(Number(event.target.value))}
            className="!w-24"
            aria-label="Overlay opacity"
            disabled={!showOverlay}
          />
        </div>
      </div>

      <div ref={frameRef} className="relative flex justify-center bg-black select-none">
        <div className="relative">
          <img
            src={ctUrl}
            alt={`CT axial slice ${slice + 1} of ${sliceCount}`}
            className="max-h-[58vh] w-auto object-contain"
            style={{ imageRendering: 'pixelated' }}
            draggable={false}
          />
          {showOverlay && (
            <img
              src={maskUrl}
              alt=""
              aria-hidden
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              style={{ opacity, imageRendering: 'pixelated' }}
              draggable={false}
            />
          )}

          {/* Radiological orientation markers */}
          <span className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 text-[10px] font-semibold text-slate-500">
            A
          </span>
          <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 text-[10px] font-semibold text-slate-500">
            P
          </span>
          <span className="pointer-events-none absolute top-1/2 left-1 -translate-y-1/2 text-[10px] font-semibold text-slate-500">
            R
          </span>
          <span className="pointer-events-none absolute top-1/2 right-1 -translate-y-1/2 text-[10px] font-semibold text-slate-500">
            L
          </span>
        </div>

        <div className="pointer-events-none absolute bottom-2 left-3 space-y-0.5 text-[11px] text-slate-400 tabular">
          <div>
            Slice <span className="text-slate-200">{slice + 1}</span> / {sliceCount}
          </div>
          <div>
            C {committedWindow.center} · W {committedWindow.width} HU
          </div>
        </div>
        <div className="pointer-events-none absolute right-3 bottom-2 flex gap-3 text-[11px]">
          <span className="flex items-center gap-1 text-slate-400">
            <span className="h-2 w-2 rounded-sm bg-sky-500" /> Liver
          </span>
          <span className="flex items-center gap-1 text-slate-400">
            <span className="h-2 w-2 rounded-sm bg-rose-500" /> Tumour
          </span>
        </div>
      </div>

      {/* Scrubber, with a strip showing where liver and tumour actually are */}
      <div className="space-y-2 border-t border-slate-800 px-3 py-3">
        <div className="flex h-3 w-full overflow-hidden rounded-sm bg-slate-800" aria-hidden>
          {Array.from({ length: sliceCount }, (_, index) => (
            <span
              key={index}
              className={
                tumourSlices.has(index)
                  ? 'bg-rose-500'
                  : liverSlices.has(index)
                    ? 'bg-sky-600/70'
                    : 'bg-transparent'
              }
              style={{ width: `${100 / sliceCount}%` }}
            />
          ))}
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => step(-1)}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            aria-label="Previous slice"
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(sliceCount - 1, 0)}
            value={slice}
            onChange={(event) => setSlice(Number(event.target.value))}
            aria-label="Slice position"
          />
          <button
            onClick={() => step(1)}
            className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            aria-label="Next slice"
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 pt-1">
          <label className="text-[11px] text-slate-400">
            <span className="flex items-center gap-1">
              <Crosshair className="h-3 w-3" /> Level {center}
            </span>
            <input
              type="range"
              min={-1000}
              max={1000}
              value={center}
              onChange={(event) => {
                setCenter(Number(event.target.value))
                setPresetKey('custom')
              }}
            />
          </label>
          <label className="text-[11px] text-slate-400">
            <span className="flex items-center gap-1">
              <Contrast className="h-3 w-3" /> Window {width}
            </span>
            <input
              type="range"
              min={1}
              max={2000}
              value={width}
              onChange={(event) => {
                setWidth(Number(event.target.value))
                setPresetKey('custom')
              }}
            />
          </label>
        </div>

        {!!findings?.lesions?.length && (
          <div className="flex flex-wrap items-center gap-1.5 pt-1">
            <span className="text-[11px] text-slate-500">Jump to lesion:</span>
            {findings.lesions.slice(0, 12).map((lesion) => (
              <button
                key={lesion.id}
                onClick={() => setSlice(lesion.largest_slice)}
                className="rounded-md bg-rose-500/15 px-2 py-0.5 text-[11px] font-medium text-rose-300 ring-1 ring-rose-500/30 hover:bg-rose-500/25"
              >
                #{lesion.id} · {lesion.volume_ml.toFixed(2)} mL
              </button>
            ))}
          </div>
        )}
        <p className="pt-1 text-[10px] text-slate-600">
          Scroll or use arrow keys to move through slices. PageUp/PageDown jumps ten.
        </p>
      </div>
    </div>
  )
}
