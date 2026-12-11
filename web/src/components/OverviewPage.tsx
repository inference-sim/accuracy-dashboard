/**
 * The Overview (#242): the latest run's accuracy at a glance, read from overview.json alone. Two questions, each with its
 * evidence: latency fidelity (TTFT and TPOT error and shape, every point; performance fidelity once throughput per GPU is in
 * the data, #251) and configuration selection (does BLIS place the
 * same configurations on the measured Pareto front). Every figure is computed here from the points in view and withheld under
 * min_points role keys; the full tables stay on the Details tab. Explanations sit in tooltips and a collapsed primer.
 */
import { Fragment, useMemo, useState } from 'react'
import {
  FRONTS, FRONT_NAMES, TOO_FEW, configLabel, figures, gapPercent, groupBy, meanDescriptive, pointsOf, pooledOrder,
  type Figure, type Metric, type OverviewDoc, type OvPoint,
} from '../overview'
import type { FigureMode } from '../route'
import { Front, METRIC_LABEL, PrimerABC, Scatter, SERIES, Sweep } from './OvCharts'
import { Dropdown } from './Dropdown'
import { Term } from './Term'

const NIGHTLY_URL = 'https://github.com/inference-sim/accuracy-dashboard/actions/workflows/api-nightly.yml'
const modelName = (doc: OverviewDoc, i: number) => doc.models[i]?.model ?? '—'
const gpuName = (doc: OverviewDoc, i: number) => (doc.gpus[i]?.label ?? '—').toUpperCase()
const workloadName = (doc: OverviewDoc, i: number) => doc.workloads[i]?.label ?? '—'
/** Section 1's name: latency fidelity, and performance fidelity once throughput per GPU stands beside the two latencies. */
const section1 = (metrics: Metric[]) => (metrics.includes('tput') ? 'Performance fidelity' : 'Latency fidelity')
/** The metrics the page shows: TTFT and TPOT always, throughput per GPU when any point carries its error (#251). */
export const metricsOf = (points: OvPoint[]): Metric[] =>
  points.some((p) => p.run.err.tput != null) ? ['ttft', 'tpot', 'tput'] : ['ttft', 'tpot']
const pct = (f: Figure, d = 1) => (f == null ? '—' : f === TOO_FEW ? 'too few' : `${f.toFixed(d)}%`)
const fmt = (n: number) => n.toLocaleString('en-US')

function Seg<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="ov-seg" role="group" aria-label={label}>
      {options.map(([v, l]) => (
        <button key={v} type="button" aria-pressed={v === value} onClick={() => onChange(v)}>
          {l}
        </button>
      ))}
    </div>
  )
}

/** "Early results" with the reason, as a tooltip: the figures rest on fewer model–GPU groups than the headline aggregates need. */
export function earlyResultsReason(doc: OverviewDoc): string {
  const d = doc.decisions
  return (
    `These figures rest on ${d?.counts.groups ?? 0} model–GPU groups, below the ${d?.min_groups ?? 10} the headline aggregates need ` +
    `(a mean over groups with a 95% bootstrap interval). Until then they are shown as descriptive figures pooled over the ` +
    `${d?.counts.cases ?? 0} decision cases, with no interval.`
  )
}

function EarlyResults({ doc, long = false }: { doc: OverviewDoc; long?: boolean }) {
  const d = doc.decisions
  return (
    <Term content={earlyResultsReason(doc)} ariaLabel="Why early results">
      <span className="ov-pill">Early results{long && d ? ` · ${d.counts.groups} model–GPU groups` : ''}</span>
    </Term>
  )
}

const Info = ({ children }: { children: React.ReactNode }) => (
  <Term content={children} ariaLabel="More information">
    <span className="ov-info">i</span>
  </Term>
)

export function OverviewPage({ doc, error, notPublished }: { doc: OverviewDoc | null; error: string | null; notPublished: boolean }) {
  if (error) {
    return (
      <div className={notPublished ? 'ov-missing' : 'viewerror'} role={notPublished ? 'status' : 'alert'}>
        <h3>{notPublished ? 'The Overview is not published for this site yet.' : 'Could not load the Overview.'}</h3>
        <p>
          {notPublished ? 'It appears after the next nightly run.' : error.replace(/\.?$/, '.')} The full results are on the{' '}
          <a href="#/?view=details">Details</a> tab.
        </p>
      </div>
    )
  }
  if (!doc) return <div className="loading">Loading the Overview…</div>
  return <OverviewBody doc={doc} />
}

function OverviewBody({ doc }: { doc: OverviewDoc }) {
  const points = useMemo(() => pointsOf(doc), [doc])
  const min = doc.min_points ?? 0
  const [mode, setMode] = useState<FigureMode>('run')
  // Throughput per GPU (#251) shows only when the data has it: an overview-1 file, or a summary from before v7, has none, and the
  // page then reads exactly as it did with TTFT and TPOT alone.
  const shown = metricsOf(points)
  const SECTION_1 = section1(shown)
  const head = Object.fromEntries(shown.map((k) => [k, figures(points, k, 'run', min, true)])) as Record<Metric, ReturnType<typeof figures>>
  const order = pooledOrder(doc)
  const f1 = meanDescriptive(doc, 'f1')
  const gap = meanDescriptive(doc, 'distance')
  const dec = doc.decisions
  return (
    <div className="ov">
      <header className="ov-hero">
        <p className="ov-kicker">Nightly validation</p>
        <h1>How accurately BLIS simulates LLM inference serving</h1>
        <p className="ov-lede">
          Every eligible benchmark point, replayed through BLIS with its exact configuration and request trace.
          <Info>
            BLIS is a deterministic, CPU-only discrete-event simulator of the serving stack: arrivals, router admission and routing,
            engine scheduling and batching, KV cache, and a per-step kernel latency model. Each point is replayed with the same model,
            precision, GPU, TP/EP/DP, engine version and flags, and the request trace the benchmark client sent. The release, the
            measurements and the run are under "Where these numbers come from" at the end of this page.
          </Info>
        </p>
        <div className="ov-qs">
          <section className="ov-card ov-q" aria-label={SECTION_1}>
            <div className="ov-qhead"><span className="ov-qn">1</span><h3>{SECTION_1}</h3><span className="ov-small">full run</span></div>
            <div className={`ov-metrics${shown.length > 2 ? ' three' : ''}`}>
              <span />
              {shown.map((k) => (
                <span key={k} className="h"><i className="ov-sw" style={{ background: SERIES[k] }} /><Term name={k} /></span>
              ))}
              <span className="rl"><Term name="mape">MAPE</Term></span>
              {shown.map((k) => <span key={k} className="v">{pct(head[k].mape)}</span>)}
              <span className="rl"><Term name="shape">shape</Term></span>
              {shown.map((k) => <span key={k} className="v s">{pct(head[k].shape)}</span>)}
              <span className="rl">within ±20%</span>
              {shown.map((k) => <span key={k} className="v s">{pct(head[k].within20, 0)}</span>)}
            </div>
            <p className="ov-qfoot">
              <b>{fmt(head.ttft.n)}</b> runs · {doc.models.length} models · {doc.gpus.length} GPUs · {fmt(head.ttft.roleKeys)} deployments{' '}
              <a href="#ov-latency">Evidence ↓</a>
            </p>
          </section>
          <section className="ov-card ov-q" aria-label="Configuration selection">
            <div className="ov-qhead"><span className="ov-qn">2</span><h3>Configuration selection</h3><span className="ov-qright"><EarlyResults doc={doc} /></span></div>
            <div className="ov-q2">
              <div>
                <div className="ov-big">{f1 == null ? '—' : f1.toFixed(2)}</div>
                {f1 == null && <div className="ov-small">not in this snapshot</div>}
                <div className="ov-q2l"><Info>Pareto-set F1: does BLIS identify the same nondominated configurations? Harmonic mean of precision and recall of BLIS's front against the measured one; mean over the four fronts, pooled over cases.</Info> Pareto-set F1</div>
              </div>
              <div>
                <div className="ov-big">{order ? `${Math.round(order.share * 100)}%` : '—'}</div>
                <div className="ov-q2l"><Info>ε-dominance agreement: of the configuration pairs where the measurements clearly prefer one (better by more than 5% on every objective of the front, same concurrency), the share where BLIS prefers the same one. Pooled over cases and the four fronts.</Info> ε-dominance agreement</div>
                {order && <div className="ov-small">{fmt(order.correct)} / {fmt(order.pairs)} decisions</div>}
              </div>
            </div>
            <p className="ov-qfoot">
              {dec ? <><b>{dec.counts.cases}</b> decision cases · {dec.counts.groups} model–GPU groups</> : 'No decision cases in this run'}{' '}
              <a href="#ov-selection">Evidence ↓</a>
            </p>
          </section>
        </div>
      </header>

      <section className="ov-sec" id="ov-latency" aria-label={`${SECTION_1} evidence`}>
        <div className="ov-sechead">
          <div>
            <h2><span className="ov-n">1</span>{SECTION_1}</h2>
            <p className="ov-cap">
              Mean <Term name="ttft" /> and <Term name="tpot" />{shown.includes('tput') && <> and <Term name="tput" /></>} per point: error and <Term name="shape">shape</Term>.
            </p>
          </div>
          <Seg label="Prediction source" value={mode} onChange={setMode} options={[['run', 'Full run'], ['estimate', 'Fast estimate']]} />
        </div>
        <div className={`ov-modenote${mode === 'estimate' ? ' est' : ''}`} role="note">
          {mode === 'run' ? (
            <>Full run: every request stepped through the event loop by <code>blis replay</code>. This is the dashboard's accuracy data.</>
          ) : (
            <>Fast estimate: <code>blis estimate</code>, priced analytically rather than stepped through the event loop. A secondary figure, on the points that have one; the headline above stays on the full run.</>
          )}
        </div>
        <ScatterPanel doc={doc} points={points} mode={mode} min={min} metrics={shown} />
        <SweepPanel doc={doc} points={points} mode={mode} metrics={shown} />
        <GroupTable doc={doc} points={points} mode={mode} min={min} metrics={shown} />
      </section>

      <section className="ov-sec" id="ov-selection" aria-label="Configuration selection evidence">
        <div className="ov-sechead">
          <div>
            <h2><span className="ov-n">2</span>Configuration selection</h2>
            <p className="ov-cap">
              Does BLIS identify the same Pareto-optimal configurations as the measured benchmarks?
              <Info>Capacity planning depends on ordering, not only on absolute error. Full run figures; BLIS alone, without the decision stage.</Info>
            </p>
          </div>
          {dec && <EarlyResults doc={doc} long />}
        </div>
        <Primer order={order} />
        {dec ? (
          <>
            <div className="ov-lead2">
              <div>
                <div className="ov-big">{order ? `${Math.round(order.share * 100)}%` : '—'}</div>
                <div className="ov-q2l"><Term name="decisionOrder">ε-dominance agreement</Term></div>
                {order && <div className="ov-small">BLIS preserves {fmt(order.correct)} of {fmt(order.pairs)} configuration decisions with a clear measured winner.</div>}
              </div>
              <div className="ov-m"><div className="ov-mv">{f1 == null ? '—' : f1.toFixed(2)}</div><div><Term name="decisionFront">Pareto-set F1</Term></div><div className="ov-small">{f1 == null ? 'Not in this snapshot. ' : ''}Does BLIS identify the same nondominated configurations?</div></div>
              <div className="ov-m"><div className="ov-mv">{gap == null ? '—' : `${gapPercent(gap).toFixed(1)}%`}</div><div><Term name="decisionDistance">Pareto coverage gap</Term></div><div className="ov-small">{gap == null ? 'Not in this snapshot. ' : ''}How far does BLIS's front fall behind the measured front?</div></div>
            </div>
            <FrontPanel doc={doc} />
            <FrontTable doc={doc} />
          </>
        ) : (
          <p className="ov-empty">This run has no decision cases.</p>
        )}
      </section>

      <section className="ov-sec" aria-label="Where these numbers come from">
        <div className="ov-sechead"><div><h2>Where these numbers come from</h2><p className="ov-cap">Every figure on this page is reproducible from these pins.</p></div></div>
        <Provenance doc={doc} />
      </section>
    </div>
  )
}

function ScatterPanel({ doc, points, mode, min, metrics }: { doc: OverviewDoc; points: OvPoint[]; mode: FigureMode; min: number; metrics: Metric[] }) {
  const [metric, setMetric] = useState<Metric>('tpot')
  const [model, setModel] = useState(-1)
  const [gpu, setGpu] = useState(-1)
  const shown = points.filter((p) => (model < 0 || p.model === model) && (gpu < 0 || p.gpu === gpu))
  const f = figures(shown, metric, mode, min)
  const names = (p: OvPoint) => `${modelName(doc, p.model)} · ${gpuName(doc, p.gpu)} · ${workloadName(doc, p.workload)}`
  return (
    <div className="ov-card ov-pad">
      <div className="ov-bh">
        <h3>Predicted vs. measured <Info>One dot per InferenceX point. x: measured request-mean latency (or throughput per GPU); y: BLIS. Log–log; the diagonal is y = x and the band is ±20%. Notes mark, among the model · GPU · ISL/OSL groups of at least {min} deployments (the tables' minimum), the one with the largest mean signed error and the one with the lowest MAPE, for the current filters.</Info></h3>
        <div className="ov-ctrls">
          <Seg label="Metric" value={metric} onChange={setMetric}
            options={([['tpot', 'TPOT'], ['ttft', 'TTFT'], ['tput', 'Throughput/GPU']] as [Metric, string][]).filter(([k]) => metrics.includes(k))} />
          <Dropdown
            ariaLabel="Model"
            value={String(model)}
            onChange={(v) => setModel(Number(v))}
            options={[{ value: '-1', label: 'All models' }, ...doc.models.map((m, i) => ({ value: String(i), label: m.model }))]}
          />
          <Dropdown
            ariaLabel="GPU"
            value={String(gpu)}
            onChange={(v) => setGpu(Number(v))}
            options={[{ value: '-1', label: 'All GPUs' }, ...doc.gpus.map((g, i) => ({ value: String(i), label: g.label.toUpperCase() }))]}
          />
        </div>
      </div>
      <div className="ov-chartgrid">
        <Scatter points={shown} metric={metric} mode={mode} names={names} minRoleKeys={min} />
        <div className="ov-side">
          <div className="k">{pct(f.within20, 0)}</div><div className="kl">within ±20%</div>
          <div className="k s">{pct(f.mape)}</div><div className="kl"><Term name="mape">MAPE</Term></div>
          <div className="k s">{pct(f.shape)}</div><div className="kl"><Term name="shape">shape</Term> error</div>
          <div className="ov-small">{fmt(f.n)} points · shape on {fmt(f.nShape)} · {fmt(f.roleKeys)} deployments</div>
        </div>
      </div>
    </div>
  )
}

function SweepPanel({ doc, points, mode, metrics }: { doc: OverviewDoc; points: OvPoint[]; mode: FigureMode; metrics: Metric[] }) {
  const sweeps = useMemo(() => {
    const out: { label: string; pts: OvPoint[]; err: number }[] = []
    for (const [, pts] of groupBy(points, (p) => p.sweep)) {
      const cs = new Set(pts.map((p) => p.concurrency))
      if (cs.size < 6 || cs.size !== pts.length) continue
      const e = pts.map((p) => (Math.abs(p.run.err.ttft ?? 0) + Math.abs(p.run.err.tpot ?? 0)) / 2)
      const p0 = pts[0]!, t = doc.topologies[p0.topology]
      out.push({
        label: `${modelName(doc, p0.model)} · ${gpuName(doc, p0.gpu)} · ${t?.label ?? '—'} · ${workloadName(doc, p0.workload)}`,
        pts,
        err: e.reduce((a, b) => a + b, 0) / e.length,
      })
    }
    return out.sort((a, b) => a.err - b.err)
  }, [doc, points])
  const [i, setI] = useState(0)
  if (!sweeps.length) return null
  const s = sweeps[Math.min(i, sweeps.length - 1)]!
  return (
    <div className="ov-card ov-pad">
      <div className="ov-bh">
        <h3>Concurrency sweeps <Info>One configuration across a concurrency sweep from a single benchmark run. All sweeps with six or more concurrencies are listed, lowest error first.</Info></h3>
        <div className="ov-ctrls">
          <Dropdown
            ariaLabel="Sweep"
            value={String(Math.min(i, sweeps.length - 1))}
            onChange={(v) => setI(Number(v))}
            options={sweeps.map((w, k) => ({ value: String(k), label: w.label }))}
          />
          <span className="ov-legend"><i className="ov-ln" />measured <i className="ov-ln dash" />BLIS</span>
        </div>
      </div>
      <div className={metrics.length > 2 ? 'ov-three' : 'ov-two'}>
        {metrics.map((k) => (
          <div key={k}>
            <div className="ov-chtitle"><b>{k === 'tput' ? 'Throughput per GPU' : `Mean ${METRIC_LABEL[k]}`}</b></div>
            <Sweep points={s.pts} metric={k} mode={mode} />
          </div>
        ))}
      </div>
    </div>
  )
}

type Dim = 'model' | 'gpu' | 'workload'
function GroupTable({ doc, points, mode, min, metrics }: { doc: OverviewDoc; points: OvPoint[]; mode: FigureMode; min: number; metrics: Metric[] }) {
  const [dim, setDim] = useState<Dim>('model')
  const [open, setOpen] = useState<Set<string>>(() => new Set())
  const label = (d: Dim, k: number) => (d === 'model' ? modelName(doc, k) : d === 'gpu' ? gpuName(doc, k) : workloadName(doc, k))
  const next: Record<Dim, [Dim, Dim]> = { model: ['gpu', 'workload'], gpu: ['model', 'workload'], workload: ['model', 'gpu'] }
  const cells = (pts: OvPoint[]) => {
    const f = metrics.map((k) => figures(pts, k, mode, min))
    return (
      <>
        <td className="num">{fmt(f[0]!.n)}</td>
        {f.map((x, i) => (
          <Fragment key={metrics[i]}><td className="num sep">{pct(x.mape)}</td><td className="num">{pct(x.shape)}</td></Fragment>
        ))}
      </>
    )
  }
  const rows: React.ReactNode[] = []
  for (const [k, pts] of groupBy(points, (p) => p[dim])) {
    const id = `${dim}:${k}`, isOpen = open.has(id)
    const toggle = () => {
      const s = new Set(open)
      if (isOpen) s.delete(id)
      else s.add(id)
      setOpen(s)
    }
    rows.push(
      <tr key={id} className={`ov-row${isOpen ? ' open' : ''}`} tabIndex={0} aria-expanded={isOpen} onClick={toggle}
        onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle() } }}>
        <td><span className="ov-chev">›</span><b>{label(dim, k)}</b></td>{cells(pts)}
      </tr>,
    )
    if (isOpen) {
      const [d1, d2] = next[dim]
      for (const [k1, p1] of groupBy(pts, (p) => p[d1])) {
        rows.push(<tr key={`${id}/${k1}`} className="ov-sub"><td>{label(d1, k1)}</td>{cells(p1)}</tr>)
        for (const [k2, p2] of groupBy(p1, (p) => p[d2])) rows.push(<tr key={`${id}/${k1}/${k2}`} className="ov-sub ov-sub2"><td>{label(d2, k2)}</td>{cells(p2)}</tr>)
      }
    }
  }
  return (
    <div className="ov-card ov-pad">
      <div className="ov-bh">
        <h3>Error by group <Info>Computed from the points shown, under the selected prediction source; a figure over fewer than {min} deployments (role keys) reads "too few", as on the Details tab. Click a row to expand it by the next dimension.</Info></h3>
        <Seg label="Group by" value={dim} onChange={(d) => { setDim(d); setOpen(new Set()) }} options={[['model', 'Model'], ['gpu', 'GPU'], ['workload', 'ISL/OSL']]} />
      </div>
      <div className="tscroll">
        <table className="ov-t">
          <thead>
            <tr><th /><th />{metrics.map((k) => <th key={k} className="grp sep" colSpan={2}>{k === 'tput' ? 'Throughput/GPU' : METRIC_LABEL[k]}</th>)}</tr>
            <tr>
              <th>{dim === 'model' ? 'Model' : dim === 'gpu' ? 'GPU' : 'ISL/OSL'}</th><th>points</th>
              {metrics.map((k) => <Fragment key={k}><th className="sep">MAPE</th><th>shape</th></Fragment>)}
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </div>
  )
}

function Primer({ order }: { order: { correct: number; pairs: number; share: number } | null }) {
  return (
    <details className="ov-card ov-primer">
      <summary><b>How to read this section</b> <span className="ov-small">· the Pareto front in a minute</span></summary>
      <div className="ov-primer-body">
        <p className="ov-primer-lead">The Pareto front is the shortlist of configurations you cannot improve on one measure without losing on another.</p>
        <div className="ov-two">
          <div>
            <p className="ov-mini">Beaten, or a real trade-off</p>
            <PrimerABC />
            <p className="ov-small">Illustrative numbers. <b>A beats B</b>: A is more than 5% better on both throughput and interactivity, so B drops off the shortlist. <b>A and C</b> trade off: C has more throughput, A is faster per user. Neither beats the other, so both are on the front.</p>
          </div>
          <div>
            <p className="ov-mini">ε-dominance agreement, one comparison</p>
            <table className="ov-t ov-primer-t">
              <thead><tr><th>same model, GPUs and load</th><th>throughput per GPU</th><th>interactivity</th></tr></thead>
              <tbody>
                <tr className="ov-sub"><td colSpan={3}><b>Measured</b></td></tr>
                <tr><td>TP4</td><td className="num">1,200</td><td className="num">48</td></tr>
                <tr><td>TP8</td><td className="num">1,000</td><td className="num">42</td></tr>
                <tr className="ov-sub"><td colSpan={3}><b>BLIS predicted</b></td></tr>
                <tr><td>TP4</td><td className="num">1,150</td><td className="num">46</td></tr>
                <tr><td>TP8</td><td className="num">1,020</td><td className="num">45</td></tr>
              </tbody>
            </table>
            <p className="ov-small"><b>Is it a clear comparison?</b> Measured, TP4 is 20% ahead on throughput and 14% on interactivity: more than 5% on both, so it counts. Had TP4 been only 3% ahead on either, the pair would be a near-tie and left out.</p>
            <p className="ov-small"><b>Does BLIS agree?</b> BLIS also ranks TP4 ahead, so this pair is a <span className="ov-ok">✓ same winner</span>. Had BLIS ranked TP8 ahead, it would be a <span className="ov-no">✗ different winner</span>.</p>
            {order && <p className="ov-small">Every clear comparison is checked this way. ε-dominance agreement is the share BLIS gets right: <b>{fmt(order.correct)} of {fmt(order.pairs)} = {Math.round(order.share * 100)}%</b>.</p>}
          </div>
        </div>
        <div className="ov-primer-q">
          <div><b>MAPE</b><span>Are BLIS's TTFT and TPOT (and throughput per GPU) numbers close to the measured ones?</span></div>
          <div><b>Pareto-set F1</b><span>Does BLIS put the same configurations on its shortlist? 1 means identical.</span></div>
          <div><b>ε-dominance agreement</b><span>When one configuration clearly beats another, does BLIS pick the same winner?</span></div>
          <div><b>Pareto coverage gap</b><span>How much better is the best measured option BLIS's shortlist misses? 0% means none is missed.</span></div>
        </div>
      </div>
    </details>
  )
}

function FrontPanel({ doc }: { doc: OverviewDoc }) {
  const cases = doc.decisions?.cases ?? []
  const [front, setFront] = useState<'XI' | 'XT' | 'IT'>('XI')
  const [i, setI] = useState(0)
  if (!cases.length) return null
  const name = (c: (typeof cases)[number]) => `${c.model} · ${c.chip.toUpperCase()} · ${c.precision.toUpperCase()} · ${c.isl}/${c.osl}`
  const c = cases[Math.min(i, cases.length - 1)]!
  const meas = c.fronts[front]?.measured ?? [], blis = new Set(c.fronts[front]?.blis ?? [])
  return (
    <div className="ov-card ov-pad">
      <div className="ov-bh">
        <h3>Configurations on the Pareto front, measured vs. BLIS</h3>
        <div className="ov-ctrls">
          <Seg label="Front" value={front} onChange={setFront} options={[['XI', 'Throughput vs. interactivity'], ['XT', 'Throughput vs. TTFT'], ['IT', 'Interactivity vs. TTFT']]} />
          <Dropdown
            ariaLabel="Decision case"
            value={String(Math.min(i, cases.length - 1))}
            onChange={(v) => setI(Number(v))}
            options={cases.map((k, n) => ({ value: String(n), label: name(k) }))}
          />
        </div>
      </div>
      <p className="ov-small">
        Measured front: <b>{meas.length}</b> configurations · BLIS front: <b>{blis.size}</b> · shared: <b>{meas.filter((x) => blis.has(x)).length}</b>
      </p>
      <p className="ov-legend">
        <span><svg width="14" height="14"><circle cx="7" cy="7" r="4.5" fill="var(--ink)" /></svg>on the measured front</span>
        <span><svg width="14" height="14"><circle cx="7" cy="7" r="6" fill="none" stroke="var(--ov-tpot)" strokeWidth="2" /></svg>on BLIS's front</span>
        <span><svg width="14" height="14"><circle cx="7" cy="7" r="6" fill="none" stroke="var(--ov-tpot)" strokeWidth="2" /><circle cx="7" cy="7" r="3.5" fill="var(--ink)" /></svg>both</span>
        <span><svg width="14" height="14"><circle cx="7" cy="7" r="3" fill="var(--line-strong)" /></svg>neither</span>
      </p>
      <div className="ov-chartgrid">
        <Front c={c} front={front} />
        <div className="ov-side">
          <div className="ov-mini">Configurations in this case</div>
          <div className="ov-small mono">{[...new Set(c.points.map((p) => configLabel(p.config)))].map((l) => <div key={l}>{l}</div>)}</div>
          <p className="ov-small">Every point is plotted at its measured values; the marks show which points each side calls Pareto-optimal. All three objectives together cannot be drawn faithfully in 2-D and appear only as a score.</p>
        </div>
      </div>
    </div>
  )
}

function FrontTable({ doc }: { doc: OverviewDoc }) {
  const od = doc.decisions?.order_descriptive?.blis ?? {}
  const pd = doc.decisions?.pooled_descriptive?.blis ?? {}
  return (
    <div className="ov-card ov-pad">
      <div className="tscroll">
        <table className="ov-t">
          <thead><tr><th>Front</th><th>ε-dominance agreement</th><th>decisions</th><th>Pareto-set F1</th><th>coverage gap</th></tr></thead>
          <tbody>
            {FRONTS.map((f) => (
              <tr key={f}>
                <td><b>{FRONT_NAMES[f]}</b></td>
                <td className="num">{od[f] ? `${Math.round(od[f].mean * 100)}%` : '—'}</td>
                <td className="num mute">{od[f] ? `${fmt(od[f].correct)} / ${fmt(od[f].pairs)}` : '—'}</td>
                <td className="num">{pd[f]?.f1 ? pd[f]!.f1!.mean.toFixed(2) : '—'}</td>
                <td className="num">{pd[f]?.distance ? `${gapPercent(pd[f]!.distance!.mean).toFixed(1)}%` : '—'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="ov-small">
        Pooled over {doc.decisions?.counts.cases ?? 0} cases, BLIS alone. Headline figures (mean over groups, 95% percentile bootstrap) publish at ≥{' '}
        {doc.decisions?.min_groups ?? 10} model–GPU groups; definitions are on the <a href="#/?view=details">Details</a> tab.
      </p>
    </div>
  )
}

function Provenance({ doc }: { doc: OverviewDoc }) {
  const p = (doc.provenance ?? {}) as Record<string, any>
  const gt = p.ground_truth ?? {}, src = (gt.sources ?? [])[0] ?? {}
  const short = (s: unknown, n = 12) => (typeof s === 'string' ? (s.length > n ? `${s.slice(0, n)}…` : s) : '—')
  const rows: [string, string][] = [
    ['BLIS release', p.blis?.release ?? '—'],
    ['BLIS commit', short(p.blis?.commit_sha)],
    ['catalog / registry', short(p.blis?.catalog)],
    ['engine model', p.simulator?.engine ? `${p.simulator.engine.kind} ${p.simulator.engine.version}` : '—'],
    ['harness commit', short(p.harness_commit)],
    ['scorer', p.scorer ?? '—'],
    ['ground truth', gt.source ?? '—'],
    ['InferenceX release', gt.release_tag ?? '—'],
    ['measurements', src.measurement_date_from ? `${src.measurement_date_from} → ${gt.measurement_date_through}` : gt.measurement_date_through ?? '—'],
    ['measurement sha256', short(gt.measurement_sha256, 16)],
    ['snapshot', doc.summary.snapshot_id ?? '—'],
    ['generated', doc.summary.generated_at ?? '—'],
    ['summary sha256', short(doc.summary.sha256, 16)],
  ]
  const runUrl = doc.run?.url ?? null
  return (
    <div className="ov-card ov-pad">
      <dl className="ov-kv">
        {rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
        <div>
          <dt>published by</dt>
          <dd>
            {runUrl ? <a href={runUrl}>the nightly run</a> : <a href={NIGHTLY_URL}>the nightly workflow</a>}
          </dd>
        </div>
      </dl>
    </div>
  )
}
