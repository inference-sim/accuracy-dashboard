/**
 * The classes page: one card per class of points (regular InferenceX, SGLang, reconstructed recipe, configiq), each with its own
 * counts, grade mix and accuracy by grade. Classes sit side by side and are never summed; a reconstructed or provisional class
 * carries its tag in its heading. The numbers are the published classes.json's, not recomputed here.
 */
import { formatCount, formatFigure, formatPct, formatScore, formatSignedPct } from '../format'
import { Banner } from './Banner'
import {
  CLASS_GRADES,
  GRADED,
  anchorTag,
  kindTag,
  statsOf,
  type ClassEntry,
  type ClassFigure,
  type ClassStat,
  type ClassesDoc,
  type RankFigure,
} from '../classes'

/** ranking.MIN_GROUPS: the groups a regret needs. */
const MIN_GROUPS = 10

const STAT_LABEL: Record<ClassStat, string> = { ttft: 'TTFT', tpot: 'TPOT', itl: 'ITL', tput: 'Throughput' }
const GRADE_LABEL: Record<string, string> = {
  G1: 'exact',
  G2: 'estimated',
  G3: 'other release, same code',
  G4: 'other release or build',
  G5: 'not scored',
}

function FigureCell({ f }: { f: ClassFigure | undefined }) {
  if (!f) return <td className="num">—</td>
  return (
    <td className="num">
      {formatFigure(f.mape)}
      {typeof f.signed_median === 'number' ? <span className="stat-hint">{` · median ${formatSignedPct(f.signed_median)}`}</span> : null}
      <span className="stat-hint">{` · ${formatCount(f.n)} pt${f.n === 1 ? '' : 's'}`}</span>
    </td>
  )
}

/** A named rank figure as a percent (regret, top-1, top-3 are fractions) or a correlation, or why it has none. */
function rank(name: string, f: RankFigure | undefined, pct: boolean): string {
  if (typeof f !== 'number') return `${name}: ${f ?? 'too few groups'}`
  return `${name} ${pct ? formatPct(f * 100) : formatScore(f)}`
}

/** Why a prospective class has no regret: too few groups to rank, or enough groups none of which could be ranked. */
function noRegret(groups: number): string {
  return groups >= MIN_GROUPS
    ? `Ranking regret: none of the ${formatCount(groups)} groups with 3 or more configurations could be ranked.`
    : `Ranking regret: too few groups (${formatCount(groups)} with 3 or more configurations; ${MIN_GROUPS} are needed).`
}

/** A prospective class's freeze and ranking, each one line under its banner. */
function Prospective({ c }: { c: ClassEntry }) {
  const r = c.regret
  const d = c.measured_dates
  return (
    <>
      {c.disclaimer ? <Banner>{c.disclaimer}</Banner> : null}
      {c.freeze ? (
        <p className="context">
          {`Frozen ${c.freeze.date ?? 'on a day not yet read'}: points are ${c.freeze.basis}; none is ever fit or selected on.`}
        </p>
      ) : null}
      {d?.first ? <p className="stat-hint">{`Measured ${d.first} to ${d.last ?? d.first}.`}</p> : null}
      {r ? (
        <p className="context">
          {typeof r.regret === 'number'
            ? `${rank('Ranking regret', r.regret, true)} over ${formatCount(r.groups)} groups of ${formatCount(r.configs ?? 0)} configurations; ${rank('top-1', r.top1, true)}, ${rank('Spearman', r.spearman, false)}.`
            : noRegret(r.groups)}
        </p>
      ) : null}
      {r?.value === 'output_tput_per_gpu' ? (
        <p className="stat-hint">Ranked by output throughput per GPU: the benchmark's recorded figure against the simulated run's.</p>
      ) : null}
    </>
  )
}

function ClassCard({ c }: { c: ClassEntry }) {
  const tag = kindTag(c.kind)
  const stats = statsOf(c)
  const n = c.counts
  return (
    <section className={`classcard kind-${c.kind}`} id={`class-${c.id}`} aria-labelledby={`class-${c.id}-h`}>
      <h2 className="sectitle" id={`class-${c.id}-h`}>
        {c.label}
        {anchorTag(c) ? <span className="pill classtag anchor"> {anchorTag(c)}</span> : null}
        {tag ? <span className="pill classtag"> {tag}</span> : null}
        {c.interim ? <span className="pill classtag interim"> interim</span> : null}
      </h2>
      {c.kind === 'prospective' ? <Prospective c={c} /> : null}
      <p className="context">{c.note}</p>
      <div className="stats">
        <div className="stat">
          <div className="stat-value">{formatCount(n.scored)}</div>
          <div className="stat-label">scored</div>
          <div className="stat-hint">{`of ${formatCount(n.points)} ${c.plain_line ? 'rows in the dataset' : 'points'}`}</div>
        </div>
        {c.plain_line ? null : (
          <div className="stat">
            <div className="stat-value">{formatCount(n.refused)}</div>
            <div className="stat-label">refused, by name</div>
            <div className="stat-hint">
              {formatCount(n.failed)} failed
              {n.withheld ? ` · ${formatCount(n.withheld)} withheld` : ''}
            </div>
          </div>
        )}
      </div>
      {c.partition ? <p className="context">{`Partition: ${c.partition}.`}</p> : null}
      {c.plain_line ? <p className="context">{c.plain_line}</p> : null}
      <div className="tscroll gradebox">
      <table className="readout gradetbl" aria-label={`${c.label}: points and accuracy by grade`}>
        <thead>
          <tr>
            <th scope="col">Grade</th>
            <th scope="col" className="num">Points</th>
            {stats.map((s) => (
              <th scope="col" key={s} className="num">
                {STAT_LABEL[s]} error
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {CLASS_GRADES.map((g) => (
            <tr key={g}>
              <th scope="row">
                {g} <span className="stat-hint">{GRADE_LABEL[g]}</span>
              </th>
              <td className="num">{formatCount(c.grades[g])}</td>
              {stats.map((s) =>
                (GRADED as readonly string[]).includes(g) ? (
                  <FigureCell key={s} f={c.accuracy_by_grade[g]?.[s]} />
                ) : (
                  <td key={s} className="num">
                    —
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
      </div>
      {Object.entries(c.figure_notes ?? {}).map(([stat, why]) => (
        <p className="context" key={stat}>
          {`${STAT_LABEL[stat as ClassStat]}: ${why}.`}
        </p>
      ))}
      {c.by_model && c.by_model.length > 0 ? (
        <table className="readout classmodels" aria-label={`${c.label}: accuracy by model`}>
          <thead>
            <tr>
              <th>Model</th>
              <th>Scored</th>
              {stats.map((s) => (
                <th key={s}>{STAT_LABEL[s]} error</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {c.by_model.map((m) => (
              <tr key={m.model}>
                <td style={{ whiteSpace: 'normal' }}>
                  {m.model}
                  {m.gap ? <span className="stat-hint">{` · ${m.gap}`}</span> : null}
                </td>
                <td className="num">{formatCount(m.scored)}</td>
                {stats.map((s) => (
                  <FigureCell key={s} f={m.accuracy[s]} />
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {c.itl_streamed_in_chunks_left_out ? (
        <p className="context">
          ITL compares one token per chunk; {formatCount(c.itl_streamed_in_chunks_left_out)} scored points streamed several tokens per
          chunk and are left out of it.
        </p>
      ) : null}
      {c.engines && c.engines.length > 0 ? (
        <table className="readout classengines" aria-label="Points by framework">
          <thead>
            <tr>
              <th>Framework</th>
              <th>Points</th>
              <th>Graded</th>
              <th>Note</th>
            </tr>
          </thead>
          <tbody>
            {c.engines.map((e) => (
              <tr key={e.engine}>
                <td>{e.engine}</td>
                <td className="num">{formatCount(e.points)}</td>
                <td className="num">{formatCount(e.graded)}</td>
                <td style={{ whiteSpace: 'normal' }}>{e.note ?? ''}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {c.refusals.length > 0 ? (
        <details className="about">
          <summary>Why points are not scored ({formatCount(c.refusals.length)} reasons)</summary>
          <table className="readout">
            <thead>
              <tr>
                <th>Reason</th>
                <th>Setting</th>
                <th>Points</th>
              </tr>
            </thead>
            <tbody>
              {c.refusals.slice(0, 12).map((r) => (
                <tr key={`${r.code}|${r.subject}`}>
                  <td>{r.code}</td>
                  <td>{r.subject || '—'}</td>
                  <td className="num">{formatCount(r.points)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {c.refusals.length > 12 ? <p>The {formatCount(c.refusals.length - 12)} smaller reasons are in classes.json.</p> : null}
        </details>
      ) : null}
      {c.substitutions.length > 0 ? (
        <details className="about">
          <summary>What differs from the run ({formatCount(c.substitutions.length)} named substitutions)</summary>
          <table className="readout">
            <thead>
              <tr>
                <th>Kind</th>
                <th>Subject</th>
                <th>Points</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {c.substitutions.map((s) => (
                <tr key={`${s.kind}|${s.subject}|${s.detail}`}>
                  <td>{s.kind}</td>
                  <td>{s.subject}</td>
                  <td className="num">{formatCount(s.points)}</td>
                  <td style={{ whiteSpace: 'normal' }}>{s.detail || '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      ) : null}
      <details className="about">
        <summary>Where these numbers come from</summary>
        <p>{c.provenance.command}</p>
        <p>{`Data pulled ${c.provenance.pulled_at}${c.provenance.derived_at ? `, derived ${c.provenance.derived_at}` : ''}.`}</p>
        <div className="about-prov">
          {Object.entries(c.provenance.heads).map(([k, v]) => (
            <div className="kv" key={k}>
              <span>{k}</span>
              <span className="v">{String(v).length > 16 ? String(v).slice(0, 12) : String(v)}</span>
            </div>
          ))}
        </div>
      </details>
    </section>
  )
}

export function Classes({ doc, error }: { doc: ClassesDoc | null; error: string | null }) {
  return (
    <div className="classes">
      <h2 className="viewhead">Classes of points</h2>
      <p className="context">
        Each class is counted on its own: the regular InferenceX run, its SGLang points shown on their own (the same points as the
        regular card's SGLang row, from the same nightly), InferenceX points scored from a reconstructed recipe (kept apart, graded G4
        at best), Red Hat's configiq dataset scored by simulation (provisional), and the vllm-ci-perf and sglang-nightly rows
        published after each source's freeze (prospective, a development split). Counts are never added across classes.
      </p>
      {error ? (
        <div className="viewerror" role="alert">
          <h3>Could not load the classes.</h3>
          <pre>
            <code>{error}</code>
          </pre>
        </div>
      ) : doc == null ? (
        <div className="loading">Loading the classes…</div>
      ) : (
        <>
          <p className="stat-hint">
            Latest run{doc.snapshot_id ? ` ${doc.snapshot_id}` : ''}, built {doc.generated_at}.
          </p>
          {doc.classes.map((c) => (
            <ClassCard key={c.id} c={c} />
          ))}
        </>
      )}
    </div>
  )
}
