/**
 * The answer first (#23): the two numbers a visitor came for, large, with one line of context.
 * v1 and v2 compute them from the points; v3 publishes them (design §11.3, COV-11, COV-13): the accuracy
 * over every graded point, G1 to G4, and beside it each grade's share and own accuracy, every
 * figure with its point count, and "too few points" for a figure under the summary's minimum.
 */
import { formatCount, formatFigure, formatPct } from '../format'
import type { Figure, GroundTruthSource, HeadlineBlock, MetricBlockPair, TierKey } from '../types'

interface Props {
  totals: MetricBlockPair
  tier: TierKey
  points: number
  models: number
  blisRelease: string | null
  dataDate: string | null
  /** v2 (API ingest): the oldest and newest measurement dates among the points, and when the
   *  API was pulled. Shown instead of `dataDate`, which for v1 is the database dump's date. */
  measuredRange?: { from: string; to: string } | null
  pulledAt?: string | null
  /** The per-source dates, when the summary has them: with a dump, each source states its own range and pull date. */
  sources?: GroundTruthSource[] | null
  /** v2: how many of the points are exact and how many estimated. The headline averages both
   *  (the "all" tier), so it says so next to the count. */
  split?: { exact: number; estimated: number } | null
  /** v3: the published headline and grade split. When given, the numbers come from it. */
  graded?: HeadlineBlock | null
}

const GRADE_LABEL: Record<string, string> = {
  G1: 'exact',
  G2: 'estimated',
  G3: 'other release, same code',
  G4: 'other release or build',
}

/** A published figure: a percentage, or "too few points" under the summary's minimum. */
function figureText(f: Figure): string {
  return formatFigure(f.mape)
}

function FigureStat({ figure, label }: { figure: Figure; label: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{figureText(figure)}</div>
      <div className="stat-label">{label}</div>
      <div className="stat-hint">
        average error · {formatCount(figure.n)} point{figure.n === 1 ? '' : 's'}
        {figure.roleKeys != null && <> · {formatCount(figure.roleKeys)} role key{figure.roleKeys === 1 ? '' : 's'}</>}
      </div>
    </div>
  )
}

/** A cell's class: right-aligned, and muted when it holds "too few points" rather than a figure. */
const numClass = (v: unknown) => (typeof v === 'number' ? 'num' : 'num toofew')

/** v3: each graded grade's share of the graded points, its count and its own accuracy. */
function GradeSplit({ h }: { h: HeadlineBlock }) {
  // Throughput per GPU (summary v7, #251): a column only when the summary publishes it.
  const tput = Object.values(h.grades).some((r) => r.tput != null)
  return (
    <div className="tscroll gradebox">
    <table className="readout gradetbl" aria-label="accuracy by grade">
      <thead>
        <tr>
          <th scope="col">Grade</th>
          <th scope="col" className="num">Points</th>
          <th scope="col" className="num">Share</th>
          <th scope="col" className="num">TTFT error</th>
          <th scope="col" className="num">TPOT error</th>
          {tput && <th scope="col" className="num">Throughput error</th>}
          <th scope="col" className="num">Role keys</th>
        </tr>
      </thead>
      <tbody>
        {(['G1', 'G2', 'G3', 'G4'] as const).map((g) => {
          const r = h.grades[g]
          return (
            <tr key={g}>
              <th scope="row">
                {g} <span className="facet">{GRADE_LABEL[g]}</span>
              </th>
              <td className="num">{formatCount(r.points)}</td>
              <td className={numClass(r.share)}>{r.share === 'too few points' ? r.share : formatPct(r.share * 100)}</td>
              <td className={numClass(r.ttft.mape)}>{figureText(r.ttft)}</td>
              <td className={numClass(r.tpot.mape)}>{figureText(r.tpot)}</td>
              {tput && <td className={numClass(r.tput?.mape)}>{r.tput ? figureText(r.tput) : '—'}</td>}
              <td className="num">{r.ttft.roleKeys != null ? formatCount(r.ttft.roleKeys) : ''}</td>
            </tr>
          )
        })}
      </tbody>
    </table>
    </div>
  )
}

function Stat({ value, label, hint }: { value: number | null | 'too few points'; label: string; hint: string }) {
  return (
    <div className="stat">
      <div className="stat-value">{formatFigure(value)}</div>
      <div className="stat-label">{label}</div>
      <div className="stat-hint">{hint}</div>
    </div>
  )
}

function rangeText(x: GroundTruthSource): string {
  const { measurement_date_from: from, measurement_date_through: to } = x
  if (!from || !to) return 'no measurements'
  return `data range ${from === to ? to : `${from} to ${to}`}`
}

export function Headline({ totals, tier, points, models, blisRelease, dataDate, measuredRange, pulledAt, sources, split, graded }: Props) {
  const t = totals[tier]
  return (
    <section className="headline" aria-label="Overall accuracy">
      {graded ? (
        <div className="stats">
          <FigureStat figure={graded.headline.ttft} label="Mean time to first token, G1 to G4" />
          <FigureStat figure={graded.headline.tpot} label="Mean time per output token, G1 to G4" />
          {graded.headline.tput && <FigureStat figure={graded.headline.tput} label="Throughput per GPU, G1 to G4" />}
        </div>
      ) : (
        <div className="stats">
          <Stat value={t.mape.ttft} label="Mean time to first token" hint="average error" />
          <Stat value={t.mape.tpot} label="Mean time per output token" hint="average error" />
        </div>
      )}
      {graded && <GradeSplit h={graded} />}
      <p className="context">
        {graded ? (
          <>
            {formatCount(graded.graded)} graded of {formatCount(graded.points)} measurement
            {graded.points === 1 ? '' : 's'}, {formatCount(graded.not_scored)} not scored
          </>
        ) : (
          <>
            {formatCount(points)} measurement{points === 1 ? '' : 's'}
          </>
        )}
        {split && split.estimated > 0 && (
          <> ({formatCount(split.exact)} exact, {formatCount(split.estimated)} estimated)</>
        )}{' '}
        · {models} model{models === 1 ? '' : 's'}
        {blisRelease && <> · BLIS {blisRelease}</>}
        {sources?.some((x) => x.id === 'dump') ? (
          sources.map((x) => (
            <span key={x.id}>
              {' '}· {x.id === 'dump' ? `InferenceX dump ${x.ref.replace(/^db-dump\//, '')}` : 'InferenceX API feed'}{' '}
              {rangeText(x)}, {x.id === 'dump' ? 'pulled' : 'API pull date'} {x.pulled_at.slice(0, 10)}
            </span>
          ))
        ) : measuredRange ? (
          <>
            {' '}· InferenceX data range{' '}
            {measuredRange.from === measuredRange.to ? measuredRange.to : `${measuredRange.from} to ${measuredRange.to}`}
            {pulledAt && <> · API pull date {pulledAt.slice(0, 10)}</>}
          </>
        ) : (
          dataDate && <> · InferenceX data from {dataDate}</>
        )}
        <span className="lower"> · lower is better</span>
      </p>
    </section>
  )
}
