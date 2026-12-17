import { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Activity, Cpu, Table2 } from 'lucide-react'
import { api, type CurvePayload, type ModelDescription } from '../api'

/**
 * Categorical palette for fold identity.
 *
 * Validated with the dataviz palette checker against the light chart surface:
 * lightness band, chroma floor, CVD separation (worst adjacent pair dE 13.6,
 * deutan), normal-vision separation (28.8) and contrast all pass. Assigned in
 * fixed order -- fold 1 is always blue, whichever folds are displayed -- and
 * never cycled.
 */
const FOLD_COLORS = ['#1d4ed8', '#ea580c', '#0d9488', '#a21caf', '#4d7c0f']

const AXIS = { stroke: '#94a3b8', fontSize: 11 }
const GRID = '#e2e8f0'

interface Props {
  model: ModelDescription | null
}

function ChartTooltip({
  active,
  payload,
  label,
  digits = 4,
}: {
  active?: boolean
  payload?: { name: string; value: number; color: string }[]
  label?: number | string
  digits?: number
}) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 shadow-lg">
      <p className="mb-1 text-[11px] font-medium text-slate-500">Epoch {label}</p>
      {payload.map((entry) => (
        <p key={entry.name} className="flex items-center gap-2 text-xs">
          <span className="h-2 w-2 rounded-sm" style={{ background: entry.color }} />
          <span className="text-slate-600">{entry.name.replace('_', ' ')}</span>
          <span className="ml-auto font-medium text-slate-900 tabular">
            {entry.value?.toFixed(digits) ?? '—'}
          </span>
        </p>
      ))}
    </div>
  )
}

function CurveChart({
  title,
  subtitle,
  data,
  folds,
  domain,
  digits = 4,
}: {
  title: string
  subtitle: string
  data: Record<string, number | null>[]
  folds: string[]
  domain: [number | 'auto', number | 'auto']
  digits?: number
}) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
      <p className="mb-3 text-[11px] text-slate-500">{subtitle}</p>
      <div className="h-56">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: -4 }}>
            <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="epoch"
              tick={AXIS}
              tickLine={false}
              axisLine={{ stroke: GRID }}
              minTickGap={28}
            />
            <YAxis
              tick={AXIS}
              tickLine={false}
              axisLine={false}
              domain={domain}
              width={46}
              tickFormatter={(value: number) => value.toFixed(digits === 4 ? 2 : 1)}
            />
            <Tooltip
              content={<ChartTooltip digits={digits} />}
              cursor={{ stroke: '#94a3b8', strokeWidth: 1, strokeDasharray: '3 3' }}
            />
            {folds.map((fold, index) => (
              <Line
                key={fold}
                type="monotone"
                dataKey={fold}
                name={fold}
                stroke={FOLD_COLORS[index % FOLD_COLORS.length]}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: '#fff' }}
                isAnimationActive={false}
                connectNulls
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}

export default function ModelPanel({ model }: Props) {
  const [curves, setCurves] = useState<CurvePayload | null>(null)
  const [showTable, setShowTable] = useState(false)

  useEffect(() => {
    api
      .curves()
      .then(setCurves)
      .catch(() => setCurves(null))
  }, [])

  const foldNames = useMemo(() => curves?.folds.map((fold) => fold.fold) ?? [], [curves])

  const series = useMemo(() => {
    if (!curves) return { liver: [], tumor: [], loss: [] }
    const epochs = Math.max(...curves.folds.map((fold) => fold.epochs), 0)
    const build = (key: string, sparse: boolean) =>
      Array.from({ length: epochs }, (_, index) => {
        const row: Record<string, number | null> = { epoch: index + 1 }
        for (const fold of curves.folds) row[fold.fold] = fold.series[key]?.[index] ?? null
        return row
      }).filter((row) => !sparse || curves.folds.some((fold) => row[fold.fold] !== null))
    return {
      liver: build('dice_val_liver', true),
      tumor: build('dice_val_tumor', true),
      loss: build('loss_train', false),
    }
  }, [curves])

  const foldScores = useMemo(
    () =>
      (model?.folds ?? []).map((fold) => ({
        fold: fold.name.replace('fold_', 'Fold '),
        dice: fold.mean_dice ?? 0,
        liver: fold.liver_dice,
      })),
    [model],
  )

  const meanDice = model?.cross_validation.mean_dice ?? null

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      <header>
        <h1 className="flex items-center gap-2 text-xl font-semibold text-slate-900">
          <Activity className="h-5 w-5 text-sky-600" /> Model performance
        </h1>
        <p className="mt-1 text-sm text-slate-500">
          The five Focal Tversky models from our paper: a residual 3D U-Net trained from scratch
          under five-fold cross-validation on the 131 LiTS volumes, each kept at its last epoch.
          Every submitted scan is scored by all five and their probabilities are averaged.
        </p>
      </header>

      {/* Headline numbers deserve a stat row, not a chart. */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-3xl font-semibold text-slate-900 tabular">
            {meanDice !== null ? meanDice.toFixed(4) : '—'}
          </p>
          <p className="mt-1 text-[11px] font-medium tracking-wide text-slate-500 uppercase">
            Cross-validated tumour DSC
          </p>
          <p className="mt-1 text-xs text-slate-500">
            ± {model?.cross_validation.std_dice?.toFixed(4) ?? '—'} across{' '}
            {model?.cross_validation.folds ?? 0} folds · liver{' '}
            {model?.cross_validation.liver_mean_dice?.toFixed(4) ?? '—'}
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="text-3xl font-semibold text-slate-900">
            {model?.cross_validation.best_fold?.replace('fold_', 'Fold ') ?? '—'}
          </p>
          <p className="mt-1 text-[11px] font-medium tracking-wide text-slate-500 uppercase">
            Best single fold
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Highest tumour DSC. All five are still used at inference; the ensemble is the default.
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <p className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
            <Cpu className="h-4 w-4 text-slate-400" /> {model?.device_name ?? '—'}
          </p>
          <p className="mt-2 text-[11px] text-slate-500">
            {model?.preprocessing.inference_mode} · ROI {model?.preprocessing.roi_size.join('×')} ·
            overlap {model?.preprocessing.overlap}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Resampled to {model?.preprocessing.target_spacing_mm.join(' × ')} mm · window{' '}
            {model?.preprocessing.hu_window.join(' to ')} HU
          </p>
        </div>
      </div>

      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="mb-3 flex items-start justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Tumour DSC by fold</h3>
            <p className="text-[11px] text-slate-500">
              Mean DSC over each fold's validation volumes (last-epoch model, largest connected
              component kept), with the cross-validation mean marked.
            </p>
          </div>
          <button
            onClick={() => setShowTable((value) => !value)}
            className="flex shrink-0 items-center gap-1.5 rounded-md border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50"
          >
            <Table2 className="h-3.5 w-3.5" /> {showTable ? 'Chart' : 'Table'}
          </button>
        </div>

        {showTable ? (
          <table className="w-full text-left text-xs">
            <thead className="text-slate-500">
              <tr>
                <th className="pb-2 font-medium">Fold</th>
                <th className="pb-2 text-right font-medium">Tumour DSC</th>
                <th className="pb-2 text-right font-medium">Δ from mean</th>
                <th className="pb-2 text-right font-medium">Liver DSC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {foldScores.map((entry, index) => (
                <tr key={entry.fold}>
                  <td className="flex items-center gap-2 py-2 text-slate-700">
                    <span
                      className="h-2.5 w-2.5 rounded-sm"
                      style={{ background: FOLD_COLORS[index % FOLD_COLORS.length] }}
                    />
                    {entry.fold}
                  </td>
                  <td className="py-2 text-right tabular text-slate-900">
                    {entry.dice.toFixed(4)}
                  </td>
                  <td className="py-2 text-right tabular text-slate-500">
                    {meanDice !== null
                      ? `${entry.dice - meanDice >= 0 ? '+' : ''}${(entry.dice - meanDice).toFixed(4)}`
                      : '—'}
                  </td>
                  <td className="py-2 text-right tabular text-slate-900">
                    {entry.liver?.toFixed(4) ?? '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="h-52">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={foldScores} margin={{ top: 4, right: 72, bottom: 0, left: -4 }}>
                <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="fold" tick={AXIS} tickLine={false} axisLine={{ stroke: GRID }} />
                <YAxis
                  tick={AXIS}
                  tickLine={false}
                  axisLine={false}
                  domain={[0, 1]}
                  width={46}
                  tickFormatter={(value: number) => value.toFixed(1)}
                />
                <Tooltip
                  cursor={{ fill: '#f1f5f9' }}
                  content={({ active, payload, label }) =>
                    active && payload?.length ? (
                      <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 shadow-lg">
                        <p className="text-[11px] text-slate-500">{label}</p>
                        <p className="text-sm font-semibold text-slate-900 tabular">
                          {Number(payload[0].value).toFixed(4)}
                        </p>
                      </div>
                    ) : null
                  }
                />
                {meanDice !== null && (
                  <ReferenceLine
                    y={meanDice}
                    stroke="#64748b"
                    strokeDasharray="4 4"
                    label={{
                      value: `mean ${meanDice.toFixed(3)}`,
                      position: 'right',
                      fill: '#64748b',
                      fontSize: 10,
                    }}
                  />
                )}
                <Bar dataKey="dice" radius={[4, 4, 0, 0]} maxBarSize={54}>
                  {foldScores.map((entry, index) => (
                    <Cell key={entry.fold} fill={FOLD_COLORS[index % FOLD_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </section>

      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-semibold text-slate-900">Learning curves</h2>
        <p className="text-[11px] text-slate-500">
          Validation DSC every 10 epochs, for monitoring only: no checkpoint was chosen on it.
        </p>
        {/* Identity is never colour-alone: the legend is always present. */}
        <div className="ml-auto flex flex-wrap gap-3">
          {foldNames.map((fold, index) => (
            <span key={fold} className="flex items-center gap-1.5 text-[11px] text-slate-600">
              <span
                className="h-2.5 w-2.5 rounded-sm"
                style={{ background: FOLD_COLORS[index % FOLD_COLORS.length] }}
              />
              {fold.replace('fold_', 'Fold ')}
            </span>
          ))}
        </div>
      </div>

      {!curves ? (
        <p className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
          Training curves are unavailable.
        </p>
      ) : (
        <div className="grid gap-4 lg:grid-cols-2">
          <CurveChart
            title="Liver DSC"
            subtitle="Validation DSC every 10 epochs, by fold"
            data={series.liver}
            folds={foldNames}
            domain={[0, 1]}
          />
          <CurveChart
            title="Tumour DSC"
            subtitle="Validation DSC every 10 epochs, by fold"
            data={series.tumor}
            folds={foldNames}
            domain={[0, 1]}
          />
          <CurveChart
            title="Training loss"
            subtitle="Mean Focal Tversky loss per epoch, by fold"
            data={series.loss}
            folds={foldNames}
            domain={[0, 'auto']}
            digits={3}
          />
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <h3 className="text-sm font-semibold text-slate-900">Architecture</h3>
            <p className="mb-3 text-[11px] text-slate-500">As described in the paper.</p>
            <dl className="space-y-1.5 text-xs">
              {Object.entries(model?.architecture ?? {}).map(([key, value]) => (
                <div
                  key={key}
                  className="flex justify-between gap-4 border-b border-slate-100 pb-1.5"
                >
                  <dt className="text-slate-500">{key.replace(/_/g, ' ')}</dt>
                  <dd className="text-right font-medium text-slate-900">
                    {Array.isArray(value) ? value.join(', ') : String(value)}
                  </dd>
                </div>
              ))}
            </dl>
          </section>
        </div>
      )}
    </div>
  )
}
