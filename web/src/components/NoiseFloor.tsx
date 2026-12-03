/**
 * The error that is attainable, beside BLIS's error: the run-to-run spread of replicate InferenceX runs of one setup
 * (orchestrator/noise_floor.py). A stratum with no replicate group says so; it never shows a number.
 */
import type { NoiseFloor, NoiseFloorRow } from '../types'

const SHOWN = ['overall', 'engine', 'chip_family', 'engine x chip_family', 'conc_band', 'model_group']

const pct = (x: number | null) => (x == null ? '' : `${x.toFixed(1)}%`)

export function NoiseFloorTable({ floor }: { floor: NoiseFloor }) {
  const keyed = new Map<string, { ttft?: NoiseFloorRow; tpot?: NoiseFloorRow }>()
  for (const r of floor.strata) {
    const k = `${r.stratum_kind}\u0000${r.stratum}`
    keyed.set(k, { ...keyed.get(k), [r.objective]: r })
  }
  const rows = [...keyed.entries()]
    .map(([k, v]) => ({ kind: k.split('\u0000')[0]!, name: k.split('\u0000')[1]!, ...v }))
    .sort((a, b) => SHOWN.indexOf(a.kind) - SHOWN.indexOf(b.kind) || a.name.localeCompare(b.name))
  return (
    <section aria-label="Noise floor">
      <h2>Error against what is attainable</h2>
      <p>
        Run-to-run spread of replicate runs (attainable error): how far one run of a setup sits from the median of its other
        runs. BLIS's error is read against it.
      </p>
      <table>
        <thead>
          <tr>
            <th>Stratum</th>
            <th>TTFT spread (MdAPE / MAPE)</th>
            <th>TPOT spread (MdAPE / MAPE)</th>
            <th>Replicate groups</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const none = !r.ttft || r.ttft.groups === 0
            return (
              <tr key={`${r.kind}/${r.name}`}>
                <td>{r.kind === 'overall' ? 'All points' : `${r.kind}: ${r.name}`}</td>
                <td>{none ? 'no replicates' : `${pct(r.ttft!.mdape)} / ${pct(r.ttft!.mape)}`}</td>
                <td>{!r.tpot || r.tpot.groups === 0 ? 'no replicates' : `${pct(r.tpot.mdape)} / ${pct(r.tpot.mape)}`}</td>
                <td>{r.ttft?.groups ?? 0}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
    </section>
  )
}
