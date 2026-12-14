/**
 * The sources page (v0.4.2 mockup, #242). First one table, a row per anchor source (InferenceX's vLLM and SGLang lanes follow it as
 * their own rows), with how many units it holds, how many are scored and why the rest are not: funnel.json (sourceRows), the
 * columns the COLUMNS list below. Then InferenceX's coverage: scored over all points by GPU and by engine (the regular class of
 * classes.json, which copies the summary's coverage), and why every other point is not scored (funnel.json): out of scope, by
 * what the funnel excludes, or in scope and refused, by G5 reason. That list adds up to the points not scored. A source with no
 * units is still a row; a coverage split classes.json does not carry is left out, never drawn empty.
 */
import type { ReactNode } from 'react'
import { formatCount } from '../format'
import type { ClassesDoc } from '../classes'
import { sourceRows, unscoredReasons, type FunnelDoc, type SourceRow } from '../sources'

interface Column {
  key: string
  header: string
  num?: boolean
  cell: (r: SourceRow) => ReactNode
}

const notScored = (r: SourceRow) => unscoredReasons(r).reduce((n, x) => n + x.units, 0)

const COLUMNS: Column[] = [
  { key: 'source', header: 'Source', cell: (r) => (r.lane ? <span style={{ paddingLeft: 16 }}>{r.lane} engine</span> : r.source) },
  { key: 'role', header: 'Role', cell: (r) => r.role ?? '' },
  { key: 'units', header: 'Units', num: true, cell: (r) => formatCount(r.stages.units) },
  { key: 'in_scope', header: 'In scope', num: true, cell: (r) => formatCount(r.stages.in_scope) },
  { key: 'scored', header: 'Scored', num: true, cell: (r) => formatCount(r.stages.scored) },
  { key: 'not_scored', header: 'Not scored', num: true, cell: (r) => formatCount(notScored(r)) },
  { key: 'main_reason', header: 'Main reason not scored', cell: (r) => {
    const top = unscoredReasons(r)[0]
    return top ? <><code>{top.reason}</code> ({formatCount(top.units)})</> : 'none'
  } },
]

/** InferenceX frameworks as the mockup groups them: vLLM, SGLang, TensorRT-LLM, every Dynamo flavour, and the rest. */
const ENGINE_GROUP = (e: string): string =>
  e === 'vllm' ? 'vLLM' : e === 'sglang' ? 'SGLang' : e === 'trt' ? 'TensorRT-LLM' : e.startsWith('dynamo-') ? 'Dynamo (any)' : 'Other'

/** The G5 reasons by group, with each code's meaning from docs/closeness-grades.md; a code in no group is shown on its own. */
const REFUSAL_GROUPS: { codes: string[]; meaning: string }[] = [
  { codes: ['value_not_recorded'], meaning: 'no source records a value the simulation needs' },
  { codes: ['field_not_modelled', 'field_not_in_release', 'field_unclassified'], meaning: "the run set an engine field BLIS does not model, or the release does not list" },
  { codes: ['engine_unsupported', 'router_unsupported', 'topology_unsupported'], meaning: "no BLIS engine for the run's engine, a router BLIS does not host, or a prefill/decode layout the stack cannot run yet" },
  { codes: ['not_in_catalog'], meaning: "the model, the chip's coefficients or the drafter is not in the catalog" },
  { codes: ['value_conflict', 'measurement_contaminated', 'blis_refused'], meaning: 'two sources disagree, the measurement is contaminated, or the simulator refused the scenario' },
]

interface Split { label: string; scored: number; total: number }

/** Scored over total as a bar, each against the largest total of its list. */
function Bars({ rows, label }: { rows: Split[]; label: string }) {
  const max = Math.max(1, ...rows.map((r) => r.total))
  return (
    <table className="src-bars" aria-label={label}>
      <tbody>
        {rows.map((r) => (
          <tr key={r.label}>
            <th scope="row">{r.label}</th>
            <td className="src-bar">
              <span className="src-track" style={{ width: `${(100 * r.total) / max}%` }}>
                <span className="src-fill" style={{ width: r.total ? `${(100 * r.scored) / r.total}%` : '0%' }} />
              </span>
            </td>
            <td className="num">{`${formatCount(r.scored)} / ${formatCount(r.total)}`}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function Coverage({ doc, classes }: { doc: FunnelDoc; classes: ClassesDoc | null }) {
  const ix = doc.funnels.inferencex
  if (!ix) return null
  const reg = classes?.classes.find((c) => c.id === 'inferencex')
  const chips: Split[] = (reg?.chips ?? []).map((c) => ({ label: c.chip.toUpperCase(), scored: c.graded, total: c.points }))
    .sort((a, b) => b.total - a.total)
  const groups = new Map<string, Split>()
  for (const e of reg?.engines ?? []) {
    const k = ENGINE_GROUP(e.engine)
    const g = groups.get(k) ?? { label: k, scored: 0, total: 0 }
    g.scored += e.graded
    g.total += e.points
    groups.set(k, g)
  }
  const engines = [...groups.values()].sort((a, b) => (a.label === 'Other' ? 1 : b.label === 'Other' ? -1 : b.total - a.total))
  const g5 = ix.g5 ?? {}
  const seen = new Set<string>()
  const refusals = REFUSAL_GROUPS.map((g) => {
    const codes = g.codes.filter((c) => (g5[c] ?? 0) > 0)
    codes.forEach((c) => seen.add(c))
    return { codes, meaning: g.meaning, units: codes.reduce((n, c) => n + (g5[c] ?? 0), 0) }
  }).filter((g) => g.units > 0)
  for (const [c, n] of Object.entries(g5)) if (!seen.has(c) && n > 0) refusals.push({ codes: [c], meaning: '', units: n })
  refusals.sort((a, b) => b.units - a.units)
  // Out of scope: what the funnel excludes before scoring. An AMD or TPU chip, and a run whose engine BLIS has no engine for
  // (engine_unsupported:<engine>, one row with the engines named); any other exclusion is its own row.
  const excluded = Object.entries(ix.excluded ?? {}).filter(([, n]) => n > 0)
  const noEngine = excluded.filter(([k]) => k.startsWith('engine_unsupported:'))
  const outOfScope: { label: ReactNode; units: number }[] = []
  for (const [k, n] of excluded) {
    if (k === 'amd_or_tpu') outOfScope.push({ label: 'an AMD or TPU chip', units: n })
    else if (!k.startsWith('engine_unsupported:')) outOfScope.push({ label: <code>{k}</code>, units: n })
  }
  if (noEngine.length) {
    outOfScope.push({
      label: <>no BLIS engine for the run's engine ({noEngine.map(([k], i) => <span key={k}>{i ? ', ' : ''}<code>{k.slice('engine_unsupported:'.length)}</code></span>)})</>,
      units: noEngine.reduce((a, [, n]) => a + n, 0),
    })
  }
  outOfScope.sort((a, b) => b.units - a.units)
  const sum = (o: Record<string, number> | undefined) => Object.values(o ?? {}).reduce((a, b) => a + b, 0)
  const noResult = sum(ix.failed) + sum(ix.no_outcome) + sum(ix.withheld)
  const { scored, units } = ix.stages
  const notScored = units - scored
  const out = outOfScope.reduce((a, r) => a + r.units, 0)
  const refused = refusals.reduce((a, r) => a + r.units, 0)
  // Whatever the funnel counts in no bucket above, so the list always adds up to the points not scored.
  const rest = notScored - out - refused - noResult
  return (
    <section className="src-sec" aria-label="InferenceX coverage">
      <h2 className="viewhead">InferenceX coverage</h2>
      <p className="src-lede">
        {`${formatCount(scored)} of ${formatCount(units)} InferenceX points scored (${units ? Math.round((100 * scored) / units) : 0}%). `}
        {`Of the ${formatCount(notScored)} not scored, ${formatCount(out)} are out of scope and ${formatCount(notScored - out)} in scope are refused or have no result; none is approximated.`}
      </p>
      <div className="src-grid">
        {chips.length || engines.length ? (
          <div className="src-card">
            {chips.length ? (
              <>
                <h3>By GPU <span className="src-small">scored / total</span></h3>
                <Bars rows={chips} label="InferenceX points scored by GPU" />
              </>
            ) : null}
            {engines.length ? (
              <>
                <h3>By engine <span className="src-small">scored / total</span></h3>
                <Bars rows={engines} label="InferenceX points scored by engine" />
              </>
            ) : null}
          </div>
        ) : null}
        {notScored > 0 ? (
          <div className="src-card">
            <h3>Why the rest are not scored <span className="src-small">{`${formatCount(notScored)} points`}</span></h3>
            {outOfScope.length ? (
              <>
                <h4>{`Out of scope · ${formatCount(out)}`}</h4>
                <ul className="src-reasons">
                  {outOfScope.map((r, k) => (
                    <li key={k}><span>{r.label}</span><span className="num">{formatCount(r.units)}</span></li>
                  ))}
                </ul>
              </>
            ) : null}
            {refusals.length || noResult || rest ? (
              <>
                <h4>{`In scope, refused or no result · ${formatCount(notScored - out)}`}</h4>
                <ul className="src-reasons">
                  {refusals.map((r) => (
                    <li key={r.codes.join('/')}>
                      <span>
                        {r.codes.map((c, i) => <span key={c}>{i ? ' / ' : ''}<code>{c}</code></span>)}
                        {r.meaning ? `: ${r.meaning}` : ''}
                      </span>
                      <span className="num">{formatCount(r.units)}</span>
                    </li>
                  ))}
                  {noResult ? <li><span>failed, withheld or with no result</span><span className="num">{formatCount(noResult)}</span></li> : null}
                  {rest ? <li><span>not scored for a reason the funnel does not break down</span><span className="num">{formatCount(rest)}</span></li> : null}
                </ul>
              </>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  )
}

function Reasons({ rows }: { rows: SourceRow[] }) {
  const all = rows.flatMap((r) => unscoredReasons(r).map((x) => ({ ...x, where: r.lane ? `${r.source}, ${r.lane}` : r.source, id: r.id })))
  if (all.length === 0) return null
  return (
    <details className="about">
      <summary>All reasons units were not scored</summary>
      <div className="tscroll">
      <table className="readout sources-table">
        <thead>
          <tr>
            <th>Source</th>
            <th>Stage</th>
            <th>Reason</th>
            <th className="num">Units</th>
          </tr>
        </thead>
        <tbody>
          {all.map((x) => (
            <tr key={`${x.id}/${x.part}/${x.reason}`}>
              <td>{x.where}</td>
              <td>{x.part}</td>
              <td>
                <code>{x.reason}</code>
              </td>
              <td className="num">{formatCount(x.units)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>
    </details>
  )
}

export function Sources({ doc, error, notPublished = false, classes = null }: {
  doc: FunnelDoc | null
  error: string | null
  notPublished?: boolean
  /** classes.json, for InferenceX's coverage by GPU and by engine; without it those two splits are left out. */
  classes?: ClassesDoc | null
}) {
  const rows = doc ? sourceRows(doc) : []
  return (
    <div className="classes src">
      <div className="src-pagehead">
        <h2 className="viewhead">Sources</h2>
        <p className="src-lede">Units per anchor source, how many are in scope and scored, and the main reason the rest are not.</p>
      </div>
      {error && notPublished ? (
        <p className="context" role="status">
          The per-source funnels are not published for this run yet. They are written by the baseline report, not by the nightly,
          so this page fills in when a baseline publishes them.
        </p>
      ) : error ? (
        <div className="viewerror" role="alert">
          <h3>Could not load the per-source funnels.</h3>
          <pre>
            <code>{error}</code>
          </pre>
        </div>
      ) : doc == null ? (
        <div className="loading">Loading the per-source funnels…</div>
      ) : (
        <>
          <div className="src-card tscroll">
          <table className="readout sources-table">
            <thead>
              <tr>
                {COLUMNS.map((c) => (
                  <th key={c.key} className={c.num ? 'num' : undefined}>
                    {c.header}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className={r.lane ? 'lane' : 'src'}>
                  {COLUMNS.map((c) => (
                    <td key={c.key} className={c.num ? 'num' : undefined}>
                      {c.cell(r)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          </div>
          <Reasons rows={rows} />
          <Coverage doc={doc} classes={classes} />
        </>
      )}
    </div>
  )
}
