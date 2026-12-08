/**
 * Parity of `blis estimate` with `blis run` for one release, by regime: what a search that screens with the estimate may
 * assume of its error. Two tables, the error at a point (level) and the error of the difference between two configurations of
 * a decision case at one concurrency; each row a regime, each objective's median, p90, p99 and max of the absolute log error.
 * The numbers are the published parity table, not recomputed here. It holds no benchmark value.
 */
import { formatCount, formatScore, shortHash } from '../format'
import { PARITY_OBJECTIVES, type ParityCell, type ParityDoc } from '../parity'

const ANY = '*'
const LABEL = { ttft: 'TTFT', tpot: 'TPOT', throughput: 'Throughput' } as const

function rows(cells: ParityCell[]) {
  const margin = cells.filter((c) => c.dataset === ANY && c.engine === ANY)
  const regimes = [...new Set(margin.map((c) => c.regime))].sort((a, b) => (a === ANY ? -1 : b === ANY ? 1 : a.localeCompare(b)))
  return regimes.map((regime) => ({
    regime,
    by: Object.fromEntries(PARITY_OBJECTIVES.map((o) => [o, margin.find((c) => c.regime === regime && c.objective === o)])),
  }))
}

function ParityTable({ title, hint, cells }: { title: string; hint: string; cells: ParityCell[] }) {
  const body = rows(cells)
  return (
    <div className="tscroll gradebox dec-box parity-box">
      <table className="readout gradetbl dectbl" aria-label={`parity: ${title}`}>
        <caption className="dec-cap">
          {title} <span className="stat-hint">{hint}</span>
        </caption>
        <thead>
          <tr>
            <th scope="col" rowSpan={2}>
              Regime
            </th>
            {PARITY_OBJECTIVES.map((o) => (
              <th key={o} scope="colgroup" colSpan={5} className="num">
                {LABEL[o]}
              </th>
            ))}
          </tr>
          <tr>
            {PARITY_OBJECTIVES.flatMap((o) => ['n', 'median', 'p90', 'p99', 'max'].map((s) => (
              <th key={`${o}${s}`} scope="col" className="num">
                {s}
              </th>
            )))}
          </tr>
        </thead>
        <tbody>
          {body.map((r) => (
            <tr key={r.regime}>
              <th scope="row">{r.regime === ANY ? 'all regimes' : r.regime}</th>
              {PARITY_OBJECTIVES.flatMap((o) => {
                const c = r.by[o] as ParityCell | undefined
                return c
                  ? [
                      <td key={`${o}n`} className="num">{formatCount(c.n)}</td>,
                      <td key={`${o}m`} className="num">{formatScore(c.median, 3)}</td>,
                      <td key={`${o}9`} className="num">{formatScore(c.p90, 3)}</td>,
                      <td key={`${o}99`} className="num">{formatScore(c.p99, 3)}</td>,
                      <td key={`${o}x`} className="num">{formatScore(c.max, 3)}</td>,
                    ]
                  : [<td key={o} colSpan={5} className="num">not answered</td>]
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Parity({ doc }: { doc: ParityDoc }) {
  const c = doc.counts
  const refused = Object.values(c.refused).reduce((a, b) => a + b, 0)
  return (
    <section className="decisions parity" aria-labelledby="parity-h">
      <h2 id="parity-h">Estimate against run</h2>
      <p className="context">
        How far <code>blis estimate</code> is from <code>blis run</code> on the same points, release {doc.release}
        {doc.commit && <> (build {shortHash(doc.commit)})</>}: {formatCount(c.answered)} of {formatCount(c.points)} points answered
        {refused > 0 && <>, {formatCount(refused)} refused</>}, {formatCount(c.difference_pairs)} configuration pairs. Errors are
        natural logarithms of the ratio of the two evaluators (0.1 is about 10 percent); each cell is the median, p90, p99 and
        maximum of the absolute error, with the number of points or pairs behind it. No measured value enters this table.
      </p>
      <ParityTable title="Level error" hint="log(estimate / run) at a point" cells={doc.level} />
      <ParityTable
        title="Difference error"
        hint="two configurations of a case at one concurrency: the estimate's log-ratio minus the run's"
        cells={doc.difference}
      />
    </section>
  )
}
