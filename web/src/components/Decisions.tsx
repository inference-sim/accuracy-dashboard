/**
 * Decision grades, beside the closeness figures: how well BLIS (alone, and with its decision stage) picks the right
 * configurations, not only how close its latencies are. Three small tables, one per grade (front F1, configuration order,
 * front distance), a row per front and one for the mean of the four, BLIS alone beside BLIS with the decision stage. Every
 * figure shows its 95 percent bootstrap interval and the groups and cases behind it; a figure over too few groups is
 * withheld as "too few points" and keeps its counts. The numbers are the summary's `decisions` block, not recomputed here.
 */
import { useState } from 'react'
import { formatCount, formatScore, shortHash } from '../format'
import {
  DECISION_FRONTS,
  type DecisionBlock,
  type DecisionCase,
  type DecisionFront,
  type DecisionGrade,
  type DecisionRow,
  type DecisionVariant,
  type DescriptiveOrder,
  type Decisions,
} from '../types'
import { Dropdown } from './Dropdown'
import { Term } from './Term'

const ROWS: DecisionRow[] = [...DECISION_FRONTS, 'mean']
const rowLabel = (r: DecisionRow) => (r === 'mean' ? 'mean of the four fronts' : r)

/** A block is withheld when it carries a reason or no mean. */
const withheld = (b: DecisionBlock) => b.reason != null || b.mean == null || !Number.isFinite(b.mean)

function plural(n: number, one: string, many = `${one}s`): string {
  return `${formatCount(n)} ${n === 1 ? one : many}`
}

function Counts({ b }: { b: DecisionBlock }) {
  return (
    <span className="stat-hint dec-counts">
      {plural(b.n_groups, 'group')} · {plural(b.n_cases, 'case')}
      {b.undefined > 0 && <> · {formatCount(b.undefined)} not defined</>}
    </span>
  )
}

/** One figure: the mean, its interval, and the counts; or the withheld text and the counts. */
function Cell({ b, extra }: { b: DecisionBlock | undefined; extra?: React.ReactNode }) {
  if (b === undefined) return <td className="num toofew">not graded</td>   // no case gave this variant
  if (withheld(b)) {
    return (
      <td className="num toofew">
        too few points
        <br />
        <Counts b={b} />
      </td>
    )
  }
  const hasInterval = b.lo != null && b.hi != null
  return (
    <td className="num">
      <span className="dec-mean">{formatScore(b.mean)}</span>
      {hasInterval && (
        <span className="stat-hint dec-interval">
          {' '}
          ({formatScore(b.lo)} to {formatScore(b.hi)}){b.approximate && <span className="dec-approx"> approximate</span>}
        </span>
      )}
      {!hasInterval && b.approximate && <span className="stat-hint dec-approx"> approximate</span>}
      <br />
      <Counts b={b} />
      {extra}
    </td>
  )
}

/** The reference and the parts under a front F1 figure. */
function f1Extra(v: DecisionVariant | undefined, row: DecisionRow): React.ReactNode {
  if (!v) return null
  const ref = v[row].f1_all
  const prec = v[row].precision
  const rec = v[row].recall
  const bits: string[] = []
  if (!withheld(ref)) bits.push(`all points ${formatScore(ref.mean)}`)
  if (!withheld(prec)) bits.push(`precision ${formatScore(prec.mean)}`)
  if (!withheld(rec)) bits.push(`recall ${formatScore(rec.mean)}`)
  if (!bits.length) return null
  return (
    <>
      <br />
      <span className="stat-hint">{bits.join(' · ')}</span>
    </>
  )
}

type Variants = { blis?: DecisionVariant; stage?: DecisionVariant }

function GradeTable({
  variants,
  title,
  grade,
  name: gname,
  label,
  hint,
  extra,
}: {
  variants: Variants
  title: string
  grade: DecisionGrade
  name: string
  label: React.ReactNode
  hint: string
  extra?: (v: DecisionVariant | undefined, row: DecisionRow) => React.ReactNode
}) {
  const name = `${title}, ${gname}`
  return (
    <div className="tscroll gradebox dec-box">
      <table className="readout gradetbl dectbl" aria-label={`decision grades: ${name}`}>
        <caption className="dec-cap">
          {label} <span className="stat-hint">{hint}</span>
        </caption>
        <thead>
          <tr>
            <th scope="col">
              <Term name="decisionFront" />
            </th>
            <th scope="col" className="num">
              BLIS alone
            </th>
            <th scope="col" className="num">
              <Term name="decisionStage" />
            </th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map((r) => (
            <tr key={r}>
              <th scope="row">{rowLabel(r)}</th>
              <Cell b={variants.blis?.[r][grade]} extra={extra?.(variants.blis, r)} />
              <Cell b={variants.stage?.[r][grade]} extra={extra?.(variants.stage, r)} />
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function GradeTables({
  variants,
  title,
  heading,
  note,
  coverage,
  descriptive,
}: {
  variants: Variants
  title: string
  heading: string
  note: React.ReactNode
  coverage: React.ReactNode
  descriptive?: Decisions['order_descriptive']
}) {
  return (
    <div className="dec-agg">
      <h3 className="dec-h3">{heading}</h3>
      <p className="context">{note}</p>
      {coverage}
      <GradeTable
        variants={variants}
        title={title}
        grade="f1"
        name="front F1"
        label={<Term name="decisionF1" />}
        hint="higher is better, 1 is perfect"
        extra={f1Extra}
      />
      <GradeTable variants={variants} title={title} grade="order" name="configuration order" label={<Term name="decisionOrder" />} hint="higher is better, 1 is perfect" />
      <GradeTable
        variants={variants}
        title={title}
        grade="distance"
        name="front distance"
        label={<Term name="decisionDistance" />}
        hint="lower is better, 0 means the predicted front covers the measured one"
      />
      {descriptive && <DescriptiveOrderTable d={descriptive} />}
    </div>
  )
}

export const DESCRIPTIVE_LABEL = 'descriptive: fewer than 10 model–GPU groups; not a headline'

function dcell(b: DescriptiveOrder | undefined) {
  if (!b) return <td className="num toofew">no ordered pair</td>
  return (
    <td className="num">
      <span className="dec-mean">{formatScore(b.mean)}</span>
      <span className="stat-hint dec-interval">
        {' '}
        ({formatScore(b.lo)} to {formatScore(b.hi)})
      </span>
      <br />
      <span className="stat-hint dec-counts">
        {plural(b.n_groups, 'group')} · {plural(b.pairs, 'ordered pair')} · {plural(b.n_cases, 'case')}
      </span>
    </td>
  )
}

/** Configuration order where fewer than the minimum number of groups have an ordered pair: shown, with its counts, and labelled. */
function DescriptiveOrderTable({ d }: { d: NonNullable<Decisions['order_descriptive']> }) {
  const fronts = DECISION_FRONTS.filter((f) => d.blis?.[f] || d.stage?.[f])
  if (fronts.length === 0) return null
  return (
    <div className="tscroll gradebox dec-box">
      <table className="readout gradetbl dectbl dec-desc" aria-label="configuration order, descriptive, pooled over cases">
        <caption className="dec-cap">
          Configuration order, pooled over cases <span className="dec-descriptive">{DESCRIPTIVE_LABEL}</span>
          <br />
          <span className="stat-hint">
            The share of all the ordered pairs named right, with the 95 percent bootstrap interval over groups. The number of
            groups and of ordered pairs is beside each figure; read it as a description of these cases, not as an estimate.
          </span>
        </caption>
        <thead>
          <tr>
            <th scope="col">
              <Term name="decisionFront" />
            </th>
            <th scope="col" className="num">
              BLIS alone
            </th>
            <th scope="col" className="num">
              <Term name="decisionStage" />
            </th>
          </tr>
        </thead>
        <tbody>
          {fronts.map((f) => (
            <tr key={f}>
              <th scope="row">{f}</th>
              {dcell(d.blis?.[f])}
              {dcell(d.stage?.[f])}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** When the decision stage answered fewer cases than BLIS alone is graded on, the two columns are not over the same cases: say so. */
function stageCoverage(d: Decisions): React.ReactNode {
  const staged = d.counts.stage_cases
  if (typeof staged !== 'number' || staged >= d.counts.cases) return null
  return (
    <p className="context dec-cover">
      The decision stage answered {formatCount(staged)} of the {formatCount(d.counts.cases)} cases; the other{' '}
      {formatCount(d.counts.cases - staged)} were not sent to it: a chip the stage's training table does not hold, or a model with no catalog graph to count its size from. They are graded for BLIS alone
      only. The “with decision stage” figures are over those {formatCount(staged)} cases and the “BLIS alone” figures over all of them.
    </p>
  )
}

/** Plain-words definitions, each with a one-line example. */
function Definitions() {
  return (
    <div className="dec-defs">
      <h3 className="dec-h3">What these words mean</h3>
      <dl>
        <dt>Point</dt>
        <dd>
          One configuration run at one concurrency. It has three numbers: throughput per GPU (X, higher is better), interactivity
          (I, 1000 over the P90 time per output token, higher is better) and the P90 time to first token (T, lower is better).
        </dd>
        <dt>Front</dt>
        <dd>
          The points that no other point of the case beats by more than 5 percent on every objective of that front. Example: on
          XI, a point at 900 tokens per second per GPU and interactivity 40 is on the front unless some other point has both more
          than 945 and more than 42.
        </dd>
        <dt>Front F1</dt>
        <dd>
          How much the predicted front matches the measured one: 1 if they are the same set, 0 if they share nothing. Example: a
          measured front of 4 points and a predicted front of 4, 3 of them shared, has precision 0.75, recall 0.75 and F1 0.75.
        </dd>
        <dt>Configuration order</dt>
        <dd>
          Take the pairs of points of different configurations at the same concurrency where the measurements show one clearly
          ahead (by more than 5 percent on every objective). The order is the share of those pairs where BLIS names the same one
          ahead. Example: 7 of 10 such pairs named correctly is 0.70.
        </dd>
        <dt>Front distance</dt>
        <dd>
          How far the predicted front falls short of covering the measured one, in log units (0.10 is about 10 percent): the
          smallest amount that, added to every objective of every predicted front point, leaves each measured front point no
          better than some predicted one. 0 or below means the predicted front covers the measured front. Example: 0.10 means
          the worst-covered measured front point is about 10 percent better, on its weakest objective, than the nearest predicted
          one.
        </dd>
      </dl>
    </div>
  )
}

const FRONT_AXES: Record<DecisionFront, ['x' | 'i' | 't', 'x' | 'i' | 't']> = {
  XI: ['x', 'i'],
  XT: ['x', 't'],
  IT: ['i', 't'],
  XIT: ['x', 'i'],
}
const AXIS_LABEL = { x: 'throughput per GPU (tokens/s)', i: 'interactivity (1/s)', t: 'P90 TTFT (s), better is up' }

function fmtNum(v: number): string {
  const a = Math.abs(v)
  return a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3)
}

type Mark = 'both' | 'extra' | 'missed' | 'none'

const MARK_TEXT: Record<Mark, string> = {
  both: 'on the measured and the predicted front',
  extra: 'on the predicted front only',
  missed: 'on the measured front only',
  none: 'on neither front',
}

function Panel({
  c,
  front,
  variant,
  title,
  onActive,
}: {
  c: DecisionCase
  front: DecisionFront
  variant: 'measured' | 'blis' | 'stage'
  title: string
  onActive: (text: string | null) => void
}) {
  const [ax, ay] = FRONT_AXES[front]
  const W = 300
  const H = 240
  const M = { l: 46, r: 10, t: 8, b: 36 }
  // Oriented value: larger is better on every axis, and T is plotted upside down so that better is always up and to the right.
  const val = (p: DecisionCase['points'][number], k: 'x' | 'i' | 't') => (k === 't' ? -Math.log(p.measured[k]) : Math.log(p.measured[k]))
  const xs = c.points.map((p) => val(p, ax))
  const ys = c.points.map((p) => val(p, ay))
  const pad = (lo: number, hi: number) => (hi - lo || 1) * 0.08
  const x0 = Math.min(...xs) - pad(Math.min(...xs), Math.max(...xs))
  const x1 = Math.max(...xs) + pad(Math.min(...xs), Math.max(...xs))
  const y0 = Math.min(...ys) - pad(Math.min(...ys), Math.max(...ys))
  const y1 = Math.max(...ys) + pad(Math.min(...ys), Math.max(...ys))
  const px = (v: number) => M.l + ((v - x0) / (x1 - x0)) * (W - M.l - M.r)
  const py = (v: number) => H - M.b - ((v - y0) / (y1 - y0)) * (H - M.t - M.b)
  const f = c.fronts[front]
  const measured = new Set(f.measured)
  const predicted = new Set(variant === 'measured' ? f.measured : (f[variant] ?? []))
  const ticks = (lo: number, hi: number, k: 'x' | 'i' | 't') =>
    [0, 0.5, 1].map((u) => {
      const o = lo + u * (hi - lo)
      return { o, label: fmtNum(Math.exp(k === 't' ? -o : o)) }
    })
  const g = variant === 'measured' ? null : c.grades[variant]?.[front]
  return (
    <figure className="dec-panel">
      <figcaption>
        <strong>{title}</strong>
        {g && (
          <span className="stat-hint">
            {' '}
            F1 {formatScore(g.f1)} · order {formatScore(g.order)} · distance {formatScore(g.distance)}
          </span>
        )}
        {variant === 'measured' && <span className="stat-hint"> {formatCount(f.measured.length)} of {formatCount(c.points.length)} points</span>}
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label={`${title}, ${front} front, ${c.key}`} className="dec-svg">
        <rect x={M.l} y={M.t} width={W - M.l - M.r} height={H - M.t - M.b} className="dec-plot" />
        {ticks(x0, x1, ax).map((t) => (
          <g key={`x${t.o}`} aria-hidden="true">
            <line x1={px(t.o)} x2={px(t.o)} y1={H - M.b} y2={H - M.b + 4} className="dec-axis" />
            <text x={px(t.o)} y={H - M.b + 15} textAnchor="middle" className="dec-tick">{t.label}</text>
          </g>
        ))}
        {ticks(y0, y1, ay).map((t) => (
          <g key={`y${t.o}`} aria-hidden="true">
            <line x1={M.l - 4} x2={M.l} y1={py(t.o)} y2={py(t.o)} className="dec-axis" />
            <text x={M.l - 6} y={py(t.o) + 3} textAnchor="end" className="dec-tick">{t.label}</text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 4} textAnchor="middle" className="dec-axlabel" aria-hidden="true">{AXIS_LABEL[ax]}</text>
        <text transform={`translate(10 ${(M.t + H - M.b) / 2}) rotate(-90)`} textAnchor="middle" className="dec-axlabel" aria-hidden="true">{AXIS_LABEL[ay]}</text>
        {c.points.map((p, n) => {
          const m: Mark = measured.has(n) && predicted.has(n) ? 'both' : predicted.has(n) ? 'extra' : measured.has(n) ? 'missed' : 'none'
          const cx = px(xs[n]!)
          const cy = py(ys[n]!)
          const text = `${p.config}, concurrency ${p.conc}: ${fmtNum(p.measured.x)} tokens/s per GPU, interactivity ${fmtNum(p.measured.i)}, P90 TTFT ${fmtNum(p.measured.t)} s (measured); ${MARK_TEXT[m]}`
          const shown = variant === 'measured' ? (measured.has(n) ? 'both' : 'none') : m
          return (
            <g
              key={n}
              tabIndex={0}
              role="img"
              aria-label={text}
              className={`dec-mark dec-${shown}`}
              onFocus={() => onActive(text)}
              onBlur={() => onActive(null)}
              onMouseEnter={() => onActive(text)}
              onMouseLeave={() => onActive(null)}
            >
              <title>{text}</title>
              <circle cx={cx} cy={cy} r={9} className="dec-ring" />
              {shown === 'extra' ? (
                <path d={`M${cx - 4} ${cy - 4}L${cx + 4} ${cy + 4}M${cx - 4} ${cy + 4}L${cx + 4} ${cy - 4}`} />
              ) : shown === 'missed' ? (
                <circle cx={cx} cy={cy} r={5} />
              ) : (
                <circle cx={cx} cy={cy} r={shown === 'both' ? 4 : 2.5} />
              )}
            </g>
          )
        })}
      </svg>
    </figure>
  )
}

function FrontFigure({ cases, epsilon }: { cases: DecisionCase[]; epsilon: number }) {
  const [key, setKey] = useState(cases[0]!.key)
  const [front, setFront] = useState<DecisionFront>('XI')
  const [active, setActive] = useState<string | null>(null)
  const c = (cases.find((k) => k.key === key) ?? cases[0])!
  const hasStage = c.fronts[front].stage !== undefined
  return (
    <div className="dec-fig">
      <h3 className="dec-h3">The fronts, case by case</h3>
      <p className="context">
        Each panel draws the case's points at their measured values. The first shows the measured front. In the other two, a
        filled circle is a point on both the measured and the predicted front, a cross is a point only the prediction put on the
        front, and a ring is a measured front point the prediction missed. Hover or focus a point to read its configuration and its
        measured figures. Tolerance ε = {formatScore(epsilon)}. {front === 'XIT' ? 'The XIT front is over all three objectives and is drawn on throughput and interactivity.' : ''}
      </p>
      <div className="dec-controls">
        <Dropdown
          ariaLabel="decision case"
          value={c.key}
          onChange={setKey}
          options={cases.map((k) => ({ value: k.key, label: `${k.model} · ${k.chip} · ${k.precision} · ${k.isl}→${k.osl}` }))}
        />
        <div role="group" aria-label="front" className="dec-fronts">
          {DECISION_FRONTS.map((f) => (
            <button key={f} type="button" aria-pressed={f === front} className={f === front ? 'dec-fbtn on' : 'dec-fbtn'} onClick={() => setFront(f)}>
              {f}
            </button>
          ))}
        </div>
      </div>
      <div className="dec-panels">
        <Panel c={c} front={front} variant="measured" title="Measured front" onActive={setActive} />
        <Panel c={c} front={front} variant="blis" title="BLIS alone" onActive={setActive} />
        {hasStage ? (
          <Panel c={c} front={front} variant="stage" title="With decision stage" onActive={setActive} />
        ) : (
          <p className="context">The decision stage did not answer this case.</p>
        )}
      </div>
      <p className="dec-readout" aria-hidden="true">
        {active ?? 'Hover over or focus a point (Tab moves between them) to read its configuration and figures here.'}
      </p>
      <CasePoints c={c} front={front} />
      <CaseTable cases={cases} />
    </div>
  )
}

const yes = (b: boolean) => (b ? 'yes' : 'no')

/** The points of the selected case as a table, for a reader who does not use the figure. */
function CasePoints({ c, front }: { c: DecisionCase; front: DecisionFront }) {
  const f = c.fronts[front]
  const m = new Set(f.measured)
  const b = new Set(f.blis)
  const st = f.stage ? new Set(f.stage) : null
  return (
    <details className="dec-points">
      <summary>Points of this case, with the {front} front each is on</summary>
      <div className="tscroll gradebox dec-box">
        <table className="readout gradetbl dectbl" aria-label={`points of ${c.key}`}>
          <thead>
            <tr>
              <th scope="col">configuration</th>
              <th scope="col" className="num">concurrency</th>
              <th scope="col" className="num">measured X</th>
              <th scope="col" className="num">measured I</th>
              <th scope="col" className="num">measured T (s)</th>
              <th scope="col" className="num">predicted X</th>
              <th scope="col" className="num">predicted I</th>
              <th scope="col" className="num">predicted T (s)</th>
              <th scope="col">on measured front</th>
              <th scope="col">on BLIS alone's front</th>
              <th scope="col">on the stage's front</th>
            </tr>
          </thead>
          <tbody>
            {c.points.map((p, n) => (
              <tr key={n}>
                <th scope="row">{p.config}</th>
                <td className="num">{formatCount(p.conc)}</td>
                <td className="num">{fmtNum(p.measured.x)}</td>
                <td className="num">{fmtNum(p.measured.i)}</td>
                <td className="num">{fmtNum(p.measured.t)}</td>
                <td className="num">{p.predicted ? fmtNum(p.predicted.x) : '—'}</td>
                <td className="num">{p.predicted ? fmtNum(p.predicted.i) : '—'}</td>
                <td className="num">{p.predicted ? fmtNum(p.predicted.t) : '—'}</td>
                <td>{yes(m.has(n))}</td>
                <td>{yes(b.has(n))}</td>
                <td>{st ? yes(st.has(n)) : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}

const cell = (v: number | null | undefined) => (v == null ? '—' : formatScore(v))

function CaseTable({ cases }: { cases: DecisionCase[] }) {
  return (
    <div className="tscroll gradebox dec-box">
      <table className="readout gradetbl dectbl" aria-label="decision grades of each case">
        <caption className="dec-cap">
          Each case <span className="stat-hint">front F1, configuration order (ordered pairs) and front distance, BLIS alone / with the decision stage</span>
        </caption>
        <thead>
          <tr>
            <th scope="col">case</th>
            <th scope="col" className="num">points</th>
            <th scope="col">front</th>
            <th scope="col" className="num">front F1</th>
            <th scope="col" className="num">order</th>
            <th scope="col" className="num">distance</th>
          </tr>
        </thead>
        <tbody>
          {cases.flatMap((c) =>
            DECISION_FRONTS.map((f, n) => {
              const a = c.grades.blis[f]
              const b = c.grades.stage?.[f]
              return (
                <tr key={`${c.key}|${f}`}>
                  {n === 0 && (
                    <th scope="rowgroup" rowSpan={4}>
                      {c.model} · {c.chip} · {c.precision} · {c.isl}→{c.osl}
                    </th>
                  )}
                  {n === 0 && <td className="num" rowSpan={4}>{formatCount(c.points.length)}</td>}
                  <td>{f}</td>
                  <td className="num">{cell(a.f1)} / {cell(b?.f1)}</td>
                  <td className="num">{cell(a.order)} / {cell(b?.order)} <span className="stat-hint">({formatCount(a.pairs)})</span></td>
                  <td className="num">{cell(a.distance)} / {cell(b?.distance)}</td>
                </tr>
              )
            }),
          )}
        </tbody>
      </table>
    </div>
  )
}

export function DecisionGrades({ d }: { d: Decisions }) {
  return (
    <section className="decisions" aria-label="Decision grades">
      <h2 className="sectitle">Decision grades</h2>
      <p className="context">
        Closeness above says how near BLIS's latencies are. These grades say whether BLIS picks the right configurations: which
        ones sit on the front, and which of two is ahead. They cover anchor units only and single-turn runs only. Each figure is
        an aggregate over the cases within a model-chip group, then across groups (the tables below also give the figures pooled
        over cases). A mean of the four fronts is shown only over the groups that have a value on every front, so it is withheld
        whenever one of its fronts is; the interval beside it is a 95 percent bootstrap interval over groups. A case needs at least {formatCount(d.case_rule.min_configs)} configurations and{' '}
        {formatCount(d.case_rule.min_concurrencies)} concurrencies. A figure over fewer than{' '}
        {formatCount(d.min_groups)} groups is withheld, and “approximate” marks an interval over fewer than 30 groups. Over{' '}
        {formatCount(d.counts.groups)} groups, {formatCount(d.counts.cases)} cases and {formatCount(d.counts.points)} points.
      </p>
      <p className="context dec-pin">
        {d.artifact ? (
          <>
            Decision stage pinned to training data <code>{shortHash(d.artifact.training_data_hash)}</code>, written at commit{' '}
            <code>{shortHash(d.artifact.writer_commit, 7)}</code>. Dominance tolerance ε = {formatScore(d.epsilon)}: one point
            beats another only if it is better by more than that on every objective.
          </>
        ) : (
          <>
            No decision-stage artifact is pinned in this run. Dominance tolerance ε = {formatScore(d.epsilon)}: one point beats
            another only if it is better by more than that on every objective.
          </>
        )}
      </p>
      <Definitions />
      <GradeTables coverage={stageCoverage(d)} variants={d.variants} title="mean over model-GPU groups" heading="Mean over model–GPU groups" note={
        <>
          For each model-chip group, the mean of the grade over its cases; then the mean of the groups. The interval is the 95
          percent bootstrap over groups. Every group counts once, however many cases it holds.
        </>
      } />
      {d.pooled && (
        <GradeTables coverage={stageCoverage(d)} descriptive={d.order_descriptive} variants={d.pooled} title="pooled over cases" heading="Pooled over cases" note={
          <>
            The way the decision stage's own artifact grades its held-out cases: front F1 is the mean over cases, each case counting
            once; configuration order is the share of all the cases' ordered pairs together, so a case with many ordered pairs
            weighs more; front distance is the mean over the cases where it is defined. The interval resamples model-chip groups.
          </>
        } />
      )}
      {d.cases && d.cases.length > 0 && <FrontFigure cases={d.cases} epsilon={d.epsilon} />}
    </section>
  )
}
