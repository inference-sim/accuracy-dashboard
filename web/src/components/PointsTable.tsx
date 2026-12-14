/**
 * Table 2 — the points table for the selected topology row (measured vs predicted vs error %
 * per concurrency), the leaf view from the mockup. Absolute units in ms (signedprobe emits µs;
 * the orchestrator converts). A missing value renders an em dash, never NaN/blank (RFC B1).
 */
import { formatMs, formatSignedPct } from '../format'
import { Term } from './Term'
import { ProvenanceTip, VersionTip } from './Provenance'
import type { FlatPoint } from '../aggregate'

interface Props {
  points: FlatPoint[]
  title: string
  /** true when a row IS selected (?sel=) but resolves to zero points in this snapshot/filter —
   *  shown distinctly from the "nothing selected yet" prompt (PR #3 review UI-c). */
  selMissing?: boolean
  /** v3: the minimum role keys under COV-13, stated beside the rows; absent on v1 and v2. */
  minRoleKeys?: number
}

// Both TTFT and TPOT render at a fixed 2 decimals — the measured/predicted values carry sub-ms
// precision, and a uniform precision keeps every cell (and both columns) directly comparable.
const MS_DIGITS = 2

/** Throughput per GPU as the points table prints it: whole tokens per second per GPU. */
const formatTok = (v: number | null | undefined) => (v == null ? '—' : Math.round(v).toLocaleString('en-US'))

/** One run in a ×N fold, as this tooltip renders it (identity is a storage concern, not shown). */
type RunRow = { point_id: string; measured: { ttft_ms: number | null; tpot_ms: number | null; tput_per_gpu?: number | null } }

/** "×N" beside a measured value that averages N InferenceX runs; its tooltip lists each run. */
export function RunsBody({ runs }: { runs: RunRow[] }) {
  // Throughput per GPU (summary v7, #251): each run's own, when the runs carry it; the shown value is their mean too.
  const tput = runs.some((r) => r.measured.tput_per_gpu != null)
  return (
    <span className="prov-body">
      <span className="prov-row">
        InferenceX ran this measurement {runs.length} times: same deployment, concurrency and day, and the same
        inputs to BLIS. The value shown is their mean.
      </span>
      <span className="prov-tbl" role="table" aria-label="each InferenceX run">
        <span className="prov-tr prov-th" role="row">
          <span role="columnheader">Run</span>
          <span role="columnheader">TTFT (ms)</span>
          <span role="columnheader">TPOT (ms)</span>
          {tput && <span role="columnheader">Throughput (tok/s/GPU)</span>}
        </span>
        {runs.map((r, i) => (
          <span className="prov-tr" role="row" key={r.point_id}>
            <span role="cell">{i + 1}</span>
            <span role="cell" className="mono">{formatMs(r.measured.ttft_ms, MS_DIGITS)}</span>
            <span role="cell" className="mono">{formatMs(r.measured.tpot_ms, MS_DIGITS)}</span>
            {tput && <span role="cell" className="mono">{formatTok(r.measured.tput_per_gpu)}</span>}
          </span>
        ))}
      </span>
    </span>
  )
}

function Runs({ runs }: { runs: NonNullable<FlatPoint['repeats']> }) {
  return (
    <>
      {' '}
      <Term content={<RunsBody runs={runs} />} ariaLabel={`mean of ${runs.length} InferenceX runs`} popClass="term-pop-wide">
        <span className="runs">×{runs.length}</span>
      </Term>
    </>
  )
}

function Cell({ v, kind }: { v: number | null | undefined; kind: 'ms' | 'err' | 'tok' }) {
  const text = kind === 'ms' ? formatMs(v ?? null, MS_DIGITS) : kind === 'tok' ? formatTok(v) : formatSignedPct(v ?? null)
  if (kind === 'err') {
    // The sign is a DIRECTION, not a judgement: predicting 15% low is as far off as 15% high, so
    // both share one neutral colour and an arrow says which way (PR #26 review). Green/red stays
    // only in the compare view, where lower error than the other run really is better.
    const dir = v == null || v === 0 ? null : v > 0 ? 'over' : 'under'
    return (
      <span className="num err" title={dir ? `BLIS predicted ${dir === 'over' ? 'higher' : 'lower'} than measured` : undefined}>
        {dir && <span className="err-dir" aria-hidden="true">{dir === 'over' ? '▲' : '▼'}</span>}
        {text}
      </span>
    )
  }
  return <>{text}</>
}

export function PointsTable({ points, title, selMissing = false, minRoleKeys }: Props) {
  // Sort by concurrency, then group repeats by vLLM version, date and sweep so they read in order.
  const sorted = [...points].sort(
    (a, b) =>
      a.concurrency - b.concurrency ||
      (a.engineVersion ?? '').localeCompare(b.engineVersion ?? '') ||
      (a.measuredDate ?? '').localeCompare(b.measuredDate ?? '') ||
      (a.sweepId ?? '').localeCompare(b.sweepId ?? ''),
  )
  // v2 snapshots date each measurement and carry its provenance; v1 has neither, and then the
  // table is exactly as before.
  const dated = sorted.some((p) => p.measuredDate)
  const withProv = sorted.some((p) => p.fidelity)
  // v2: InferenceX runs of one measurement with identical BLIS inputs arrive folded into one point
  // (`repeats`), shown once with the runs' mean. A concurrency still repeated here is two
  // measurements that differ (rare): a column numbers their InferenceX sweeps, each with its trend.
  const folded = sorted.some((p) => (p.repeats?.length ?? 0) > 1)
  // Throughput per GPU (summary v7, #251): three columns when any point of the deployment carries it.
  const tput = sorted.some((p) => p.measTput != null || p.errTput != null)
  const v2Sweeps = sorted.every((p) => p.sweepId)
  const repeated = new Set(sorted.map((p) => p.concurrency)).size < sorted.length
  const sweepCol = v2Sweeps && repeated
  const sweepNo = new Map<string, number>()
  for (const p of sorted) if (p.sweepId && !sweepNo.has(p.sweepId)) sweepNo.set(p.sweepId, sweepNo.size + 1)
  // Repeats at one concurrency read in sweep order (1, 2, …), not by the sweep's id.
  if (sweepCol)
    sorted.sort((a, b) => a.concurrency - b.concurrency || sweepNo.get(a.sweepId!)! - sweepNo.get(b.sweepId!)!)
  // Surface why shape is absent for this sweep, if the scorer recorded a reason — previously
  // shapeReason was carried on every point but never shown (PR #3 review UI-c).
  const shapeReason = sorted.find((p) => p.shapeReason)?.shapeReason ?? null
  // Nothing picked yet: one quiet hint instead of an empty boxed panel on first view (#23).
  if (sorted.length === 0 && !selMissing) {
    return (
      <p className="pts-hint">
        Expand a model above and pick a deployment to see each measurement next to its prediction.
      </p>
    )
  }
  return (
    <>
      <div className="tbl-title" style={{ marginTop: 26 }}>
        {title}{' '}
        <span className="facet">measured vs predicted per concurrency · absolute units · error %</span>
      </div>
      <div className="tscroll">
        {sorted.length === 0 ? (
          selMissing ? (
            <div className="pts-empty">
              That topology isn’t in this snapshot (it may have aged out, differ by run, or be hidden
              by the current grade filter). Pick a row below, or change the grade.
            </div>
          ) : (
            <div className="pts-empty">Expand a model above and pick a deployment to see each measurement next to its prediction.</div>
          )
        ) : (
          <table className="readout pts">
            <thead>
              <tr className="grp">
                <th rowSpan={2} style={{ verticalAlign: 'bottom' }}>
                  Concurrency
                </th>
                {/* keep-case: the brand is vLLM, not VLLM — opt this header out of the grp uppercase rule */}
                <th rowSpan={2} className="keepcase" style={{ verticalAlign: 'bottom' }}>
                  vLLM
                </th>
                {dated && (
                  <th rowSpan={2} style={{ verticalAlign: 'bottom' }}>
                    InferenceX run date
                  </th>
                )}
                {sweepCol && (
                  <th rowSpan={2} style={{ verticalAlign: 'bottom' }}>
                    InferenceX sweep
                  </th>
                )}
                {withProv && (
                  <th rowSpan={2} style={{ verticalAlign: 'bottom' }}>
                    <Term name="provenance" />
                  </th>
                )}
                <th className="sep" colSpan={3}>
                  mean <Term name="ttft" /> (ms)
                </th>
                <th className="sep" colSpan={3}>
                  mean <Term name="tpot" /> (ms)
                </th>
                {tput && (
                  <th className="sep" colSpan={3}>
                    <Term name="tput" /> (tok/s/GPU)
                  </th>
                )}
              </tr>
              <tr className="col">
                <th className="sep">meas</th>
                <th>pred</th>
                <th>err</th>
                <th className="sep">meas</th>
                <th>pred</th>
                <th>err</th>
                {tput && (
                  <>
                    <th className="sep">meas</th>
                    <th>pred</th>
                    <th>err</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {sorted.map((p, i) => (
                // A concurrency can repeat (v1: different vLLM builds; v2: separate InferenceX
                // sweeps), so concurrency alone is not a unique key — index disambiguates.
                <tr key={`${p.concurrency}-${i}`}>
                  <td className="mono">{p.concurrency}</td>
                  <td className="mono">
                    {p.engineVersion ? <VersionTip version={p.engineVersion} fidelity={p.fidelity} /> : <span className="marker">—</span>}
                  </td>
                  {dated && <td className="mono">{p.measuredDate ?? <span className="marker">—</span>}</td>}
                  {sweepCol && <td className="mono">{sweepNo.get(p.sweepId!)}</td>}
                  {withProv && (
                    <td className="prov-cell">
                      <ProvenanceTip fidelity={p.fidelity} />
                    </td>
                  )}
                  <td className="sep mono">
                    <Cell v={p.measTtftMs} kind="ms" />
                    {p.repeats && p.repeats.length > 1 && <Runs runs={p.repeats} />}
                  </td>
                  <td className="mono">
                    <Cell v={p.predTtftMs} kind="ms" />
                  </td>
                  <td className="e">
                    <Cell v={p.errTtft} kind="err" />
                  </td>
                  <td className="sep mono">
                    <Cell v={p.measTpotMs} kind="ms" />
                  </td>
                  <td className="mono">
                    <Cell v={p.predTpotMs} kind="ms" />
                  </td>
                  <td className="e">
                    <Cell v={p.errTpot} kind="err" />
                  </td>
                  {tput && (
                    <>
                      <td className="sep mono">
                        <Cell v={p.measTput} kind="tok" />
                      </td>
                      <td className="mono">
                        <Cell v={p.predTput} kind="tok" />
                      </td>
                      <td className="e">
                        <Cell v={p.errTput} kind="err" />
                      </td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
      {shapeReason && (
        <p className="pts-note notscored-detail">
          <b>shape not scored:</b> {shapeReason}
        </p>
      )}
      {sorted.length > 0 && minRoleKeys != null && (
        <p className="pts-note">
          Every point is listed here. No accuracy is shown over fewer than {minRoleKeys} role keys (a role key
          is one deployment under one benchmark type), however many points they hold.
        </p>
      )}
      {sorted.length > 0 && (
        <p className="pts-note">
          <b>▲</b> BLIS predicted higher than measured · <b>▼</b> lower. Both are equally off; the
          size of the number is what matters.
        </p>
      )}
      {sorted.length > 0 && (
        <p className="pts-note">
          Each value is a <b>mean over the run’s requests</b>: mean TTFT over every measured request, and
          mean TPOT = (latency − TTFT) ÷ (output tokens − 1), averaged over requests with more than one
          output token. Not a median or a tail percentile. Measured means come from InferenceX’s
          benchmark client; predicted means from BLIS replaying the same requests, computed the same way.
          {tput && (
            <>
              {' '}Throughput per GPU is prompt plus output tokens per second over every GPU of the deployment, prefill GPUs
              included (InferenceX’s tput_per_gpu); BLIS’s counts the same requests over the same window.
            </>
          )}
          {folded && (
            <>
              {' '}A value marked <b>×N</b> is the mean of N InferenceX runs of the same measurement: same
              deployment, concurrency and day, and the same inputs to BLIS. Hover it for each run.
            </>
          )}
          {sweepCol ? (
            <>
              {' '}Rows repeated at one concurrency are separate InferenceX sweeps of this deployment, numbered
              in the sweep column. Each sweep’s trend is measured on its own.
            </>
          ) : (
            !v2Sweeps && <> Repeated rows at one concurrency are the same deployment measured on different vLLM builds.</>
          )}
        </p>
      )}
    </>
  )
}
