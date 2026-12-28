/**
 * The support level of every chip and engine (support.json), beside the headline: the level, the release whose prices it judged,
 * its evidence, and for a stewarded chip its band with its 95% interval. The stewarded band is the steward's evidence and is
 * never in the headline above (COV-11).
 */
import { formatCount, formatPct } from '../format'
import type { SupportBand, SupportDoc, SupportFigure } from '../support'

function figure(f: SupportFigure): string {
  return f === 'too few points' ? f : `${formatPct(f.median)} (95% ${formatPct(f.ci95[0])} to ${formatPct(f.ci95[1])})`
}

function band(b: SupportBand | null): string {
  if (b == null) return 'none'
  const missing = b.missing ? `, ${formatCount(b.missing)} missing` : ''
  return `TTFT ${figure(b.metrics.ttft)}, TPOT ${figure(b.metrics.tpot)}; ${formatCount(b.role_keys)} role keys${missing}`
}

export function Support({ doc, error }: { doc: SupportDoc | null; error: string | null }) {
  if (error) return <p className="dek">Support levels could not be read: {error}</p>
  if (doc == null) return null
  return (
    <section aria-label="Support levels">
      <h2 className="sectitle">Support level by chip</h2>
      <p className="dek">
        Each level judges the prices of the release it names. A stewarded band is the steward's own evidence: it is never in the headline.
      </p>
      <table className="readout">
        <thead>
          <tr>
            <th>Chip</th><th>Engine</th><th>Level</th><th>Judged</th><th>Evidence</th><th>Calibrated</th><th>Stewarded band</th>
          </tr>
        </thead>
        <tbody>
          {doc.levels.map((l) => (
            <tr key={`${l.chip}/${l.engine}`} title={l.reason}>
              <td>{l.chip}</td>
              <td>{l.engine}</td>
              <td>{l.level}{l.refresh_lapsed ? ' (refresh overdue)' : ''}</td>
              <td>{l.judged.tag}</td>
              <td>{l.evidence}</td>
              <td title={l.calibrated.reason}>{l.calibrated.holds ? 'yes' : 'no'}</td>
              <td className="num">{l.stewarded ? band(l.band) : ''}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
