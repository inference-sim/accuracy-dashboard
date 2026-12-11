/**
 * The Overview's charts (#242), in plain SVG so they render on the server and in tests: predicted vs. measured, a concurrency
 * sweep, a decision case's Pareto front, and the primer's A/B/C illustration. Every value drawn comes from overview.json.
 * Measured is always ink and solid, BLIS always dashed or ringed; TPOT is teal, TTFT orange and throughput per GPU violet (the
 * three validated together for colour-vision deficiency).
 */
import type { DecisionCaseView, Metric, OvPoint } from '../overview'
import { configLabel, figuresOf } from '../overview'
import type { FigureMode } from '../route'

export const SERIES: Record<Metric, string> = { ttft: 'var(--ov-ttft)', tpot: 'var(--ov-tpot)', tput: 'var(--ov-tput)' }

export const ms = (v: number) =>
  v === 0 ? '0' : v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: v >= 10000 ? 0 : 1 })} s` : v >= 10 ? `${Math.round(v)} ms` : `${v.toFixed(v < 1 ? 2 : 1)} ms`
/** Throughput per GPU as a tick (no unit: the axis title states it) and as a value. */
const tokTick = (v: number) =>
  v === 0 ? '0' : v >= 1000 ? `${(v / 1000).toLocaleString('en-US', { maximumFractionDigits: v >= 10000 ? 0 : 1 })}k` : `${Math.round(v)}`
export const tok = (v: number) => `${Math.round(v).toLocaleString('en-US')} tok/s/GPU`
/** A metric's value as a chart prints it: latencies in ms or s, throughput per GPU in tok/s/GPU. */
export const valueOf = (metric: Metric) => (metric === 'tput' ? tok : ms)
const tickOf = (metric: Metric) => (metric === 'tput' ? tokTick : ms)
export const METRIC_LABEL: Record<Metric, string> = { ttft: 'TTFT', tpot: 'TPOT', tput: 'throughput per GPU' }
const axisTitle = (metric: Metric) => (metric === 'tput' ? 'throughput per GPU, tok/s/GPU' : METRIC_LABEL[metric])
const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(0)}%`
const decades = (lo: number, hi: number) => {
  const out: number[] = []
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e)
  return out
}
const ticks125 = (lo: number, hi: number) => {
  const out: number[] = []
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const q of [1, 2, 5]) {
      const v = q * 10 ** e
      if (v >= lo && v <= hi) out.push(v)
    }
  return out
}

/** A note: a dashed ring on its target and a label offset from it, kept inside the plot, joined by a short leader. */
function Note({ x, y, dx, dy, lines, box }: { x: number; y: number; dx: number; dy: number; lines: string[]; box: { l: number; t: number; r: number; b: number } }) {
  const anchor = dx < 0 ? 'end' : 'start'
  const w = Math.max(...lines.map((s) => s.length)) * 6.6, h = lines.length * 15
  let lx = x + dx, ly = y + dy
  const left = anchor === 'end' ? lx - w : lx, right = anchor === 'end' ? lx : lx + w
  if (left < box.l) lx += box.l - left
  if (right > box.r) lx -= right - box.r
  if (ly - 11 < box.t) ly = box.t + 11
  if (ly + h > box.b) ly = box.b - h
  const ex = Math.max(anchor === 'end' ? lx - w : lx, Math.min(x, anchor === 'end' ? lx : lx + w))
  const ey = Math.max(ly - 11, Math.min(y, ly + h - 11))
  const d = Math.hypot(ex - x, ey - y)
  return (
    <g className="ov-anno">
      <circle cx={x} cy={y} r={13} fill="none" stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="3 2" />
      {d > 17 && <line x1={ex} y1={ey} x2={x + ((ex - x) / d) * 13} y2={y + ((ey - y) / d) * 13} stroke="var(--faint)" />}
      {lines.map((s, i) => (
        <text key={i} x={lx} y={ly + i * 15} textAnchor={anchor} className={i ? '' : 'h'}>
          {s}
        </text>
      ))}
    </g>
  )
}

/** `minRoleKeys` is the page's role-key minimum: a note names only a group whose points come from at least that many
 *  deployments, so a note never shows a figure the tables withhold (COV-13). */
export function Scatter({ points, metric, mode, names, minRoleKeys }: { points: OvPoint[]; metric: Metric; mode: FigureMode; names: (p: OvPoint) => string; minRoleKeys: number }) {
  const W = 760, H = 580, m = { l: 62, r: 12, t: 10, b: 42 }, pw = W - m.l - m.r, ph = H - m.t - m.b
  const pts = points.filter((p) => p.measured[metric] != null && figuresOf(p, mode).pred[metric] != null)
  if (!pts.length) return <p className="ov-empty">No point has a {mode === 'estimate' ? 'fast estimate' : 'prediction'} here.</p>
  let lo = Infinity, hi = 0
  for (const p of pts) {
    const a = p.measured[metric]!, b = figuresOf(p, mode).pred[metric]!
    lo = Math.min(lo, a, b)
    hi = Math.max(hi, a, b)
  }
  lo = 10 ** Math.floor(Math.log10(lo))
  hi = Math.max(10 ** Math.ceil(Math.log10(hi)), lo * 100)
  const L0 = Math.log10(lo), L1 = Math.log10(hi)
  const X = (v: number) => m.l + ((Math.log10(v) - L0) / (L1 - L0)) * pw
  const Y = (v: number) => m.t + ph - ((Math.log10(v) - L0) / (L1 - L0)) * ph
  const r = pts.length > 1500 ? 2.3 : pts.length > 300 ? 3.1 : 4.2
  const op = pts.length > 1500 ? 0.32 : 0.6
  // notes: among model · GPU · ISL/OSL groups that clear the role-key minimum, the one with the largest mean signed error and
  // the one with the lowest MAPE
  const groups = new Map<string, OvPoint[]>()
  for (const p of pts) {
    const k = `${p.model}|${p.gpu}|${p.workload}`
    groups.set(k, [...(groups.get(k) ?? []), p])
  }
  const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1]!
  const stats = [...groups.values()].filter((g) => new Set(g.map((p) => p.roleKey)).size >= Math.max(1, minRoleKeys)).map((g) => {
    const e = g.map((p) => figuresOf(p, mode).err[metric] ?? 0)
    return { g, bias: e.reduce((a, b) => a + b, 0) / e.length, mape: e.reduce((a, b) => a + Math.abs(b), 0) / e.length }
  })
  const worst = stats.length ? stats.reduce((a, b) => (Math.abs(b.bias) > Math.abs(a.bias) ? b : a)) : null
  const rest = stats.filter((s) => s !== worst)
  const best = rest.length ? rest.reduce((a, b) => (b.mape < a.mape ? b : a)) : null
  const M = METRIC_LABEL[metric], V = valueOf(metric), T = tickOf(metric)
  const at = (s: NonNullable<typeof worst>) => ({ x: X(med(s.g.map((p) => p.measured[metric]!))), y: Y(med(s.g.map((p) => figuresOf(p, mode).pred[metric]!))) })
  const box = { l: m.l + 8, t: m.t + 8, r: W - m.r - 8, b: H - m.b - 8 }
  const ul = { dx: -110, dy: -150, box }
  const lr = { dx: 120, dy: 130, box }
  const over = (worst?.bias ?? 0) > 0
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="ov-chart" role="img" aria-label={`BLIS ${M} against measured ${M}, one dot per point`}>
      <path
        d={`M${X(lo)},${Y(lo * 1.2)} L${X(hi / 1.2)},${Y(hi)} L${X(hi)},${Y(hi)} L${X(hi)},${Y(hi * 0.8)} L${X(lo / 0.8)},${Y(lo)} L${X(lo)},${Y(lo)} Z`}
        fill="var(--ov-band)"
      />
      <g className="ov-axis">
        {decades(lo, hi).map((t) => (
          <g key={t}>
            <line x1={X(t)} x2={X(t)} y1={m.t} y2={m.t + ph} stroke="var(--ov-grid)" />
            <line y1={Y(t)} y2={Y(t)} x1={m.l} x2={m.l + pw} stroke="var(--ov-grid)" />
            <text x={X(t)} y={m.t + ph + 16} textAnchor="middle">{T(t)}</text>
            <text x={m.l - 7} y={Y(t) + 4} textAnchor="end">{T(t)}</text>
          </g>
        ))}
        <text x={m.l + pw / 2} y={H - 4} textAnchor="middle" className="t">Measured {axisTitle(metric)} →</text>
        <text x={-(m.t + ph / 2)} y={12} transform="rotate(-90)" textAnchor="middle" className="t">BLIS {axisTitle(metric)} →</text>
      </g>
      <line x1={X(lo)} y1={Y(lo)} x2={X(hi)} y2={Y(hi)} stroke="var(--ink)" strokeWidth={1} opacity={0.55} />
      <g fill={SERIES[metric]} opacity={op}>
        {pts.map((p) => {
          const f = figuresOf(p, mode)
          return (
            <circle key={p.row} cx={X(p.measured[metric]!)} cy={Y(f.pred[metric]!)} r={r}>
              <title>{`${names(p)} · c = ${p.concurrency}\n${M} measured ${V(p.measured[metric]!)} · BLIS ${V(f.pred[metric]!)} (${signed(f.err[metric] ?? 0)})`}</title>
            </circle>
          )
        })}
      </g>
      {worst && (
        <Note {...at(worst)} {...(over ? ul : lr)} lines={[names(worst.g[0]!), `${M} ${over ? 'over' : 'under'}-predicted, mean ${signed(worst.bias)}`, `${worst.g.length} points`]} />
      )}
      {best && <Note {...at(best)} {...(over ? lr : ul)} lines={[names(best.g[0]!), `${M} MAPE ${best.mape.toFixed(1)}%`, `${best.g.length} points`]} />}
    </svg>
  )
}

export function Sweep({ points, metric, mode }: { points: OvPoint[]; metric: Metric; mode: FigureMode }) {
  const W = 420, H = 270, m = { l: 54, r: 12, t: 10, b: 36 }, pw = W - m.l - m.r, ph = H - m.t - m.b
  const P = points.filter((p) => p.measured[metric] != null && figuresOf(p, mode).pred[metric] != null).sort((a, b) => a.concurrency - b.concurrency)
  if (P.length < 2) return <p className="ov-empty">No {mode === 'estimate' ? 'fast estimate' : 'prediction'} for this sweep.</p>
  const cs = P.map((p) => p.concurrency)
  const c0 = Math.log2(cs[0]!), c1 = Math.log2(cs[cs.length - 1]!)
  const meas = (p: OvPoint) => p.measured[metric]!
  const pred = (p: OvPoint) => figuresOf(p, mode).pred[metric]!
  const ymax = Math.max(...P.flatMap((p) => [meas(p), pred(p)])) * 1.12
  const X = (c: number) => m.l + ((Math.log2(c) - c0) / (c1 - c0 || 1)) * pw
  const Y = (v: number) => m.t + ph - (v / ymax) * ph
  const step = ymax / 4, mag = 10 ** Math.floor(Math.log10(step))
  const nice = [1, 2, 2.5, 5, 10].map((q) => q * mag).find((q) => q >= step) ?? step
  const gy: number[] = []
  for (let v = 0; v <= ymax; v += nice) gy.push(v)
  const errs = P.map((p) => figuresOf(p, mode).err[metric] ?? 0)
  let upto: number | null = null
  for (let i = 0; i < errs.length; i++) {
    if (Math.abs(errs[i]!) <= 10) upto = P[i]!.concurrency
    else break
  }
  const w = errs.reduce((a, v, i) => (Math.abs(v) > Math.abs(errs[a]!) ? i : a), 0)
  const line = (f: (p: OvPoint) => number) => P.map((p) => `${X(p.concurrency)},${Y(f(p))}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="ov-chart" role="img" aria-label={`${metric === 'tput' ? 'Throughput per GPU' : `Mean ${METRIC_LABEL[metric]}`} by concurrency, measured and BLIS`}>
      <g className="ov-axis">
        {gy.map((v) => (
          <g key={v}>
            <line x1={m.l} x2={m.l + pw} y1={Y(v)} y2={Y(v)} stroke="var(--ov-grid)" />
            <text x={m.l - 7} y={Y(v) + 4} textAnchor="end">{tickOf(metric)(v)}</text>
          </g>
        ))}
        {cs.map((c) => (
          <text key={c} x={X(c)} y={m.t + ph + 15} textAnchor="middle">{c}</text>
        ))}
        <text x={m.l + pw / 2} y={H - 3} textAnchor="middle" className="t">concurrency</text>
      </g>
      <polyline points={line(meas)} fill="none" stroke="var(--ink)" strokeWidth={2} />
      <polyline points={line(pred)} fill="none" stroke={SERIES[metric]} strokeWidth={2} strokeDasharray="5 4" />
      {P.map((p) => (
        <g key={p.row}>
          <circle cx={X(p.concurrency)} cy={Y(meas(p))} r={3.5} fill="var(--ink)" stroke="var(--panel)" strokeWidth={1.5} />
          <circle cx={X(p.concurrency)} cy={Y(pred(p))} r={3.5} fill={SERIES[metric]} stroke="var(--panel)" strokeWidth={1.5}>
            <title>{`c = ${p.concurrency}: measured ${valueOf(metric)(meas(p))} · BLIS ${valueOf(metric)(pred(p))} (${signed(errs[P.indexOf(p)]!)})`}</title>
          </circle>
        </g>
      ))}
      <circle cx={X(P[w]!.concurrency)} cy={Y(pred(P[w]!))} r={8} fill="none" stroke="var(--muted)" strokeWidth={1.2} strokeDasharray="3 2" />
      <g className="ov-anno">
        <text x={m.l + 10} y={m.t + 14} className="h">{upto != null ? `Within ±10% up to c = ${upto}` : `Outside ±10% from c = ${cs[0]!}`}</text>
        <text x={m.l + 10} y={m.t + 29}>{`Largest gap ${signed(errs[w]!)} at c = ${P[w]!.concurrency} (ringed)`}</text>
      </g>
    </svg>
  )
}

/** Axes as InferenceX draws them: throughput per GPU on y; interactivity or P90 TTFT on x. */
export const FRONT_AXES: Record<'XI' | 'XT' | 'IT', { x: 'i' | 't'; y: 'x' | 't'; reverseY: boolean; better: string }> = {
  XI: { x: 'i', y: 'x', reverseY: false, better: 'better ↗' },
  XT: { x: 't', y: 'x', reverseY: false, better: 'better ↖' },
  IT: { x: 'i', y: 't', reverseY: true, better: 'better ↗' },
}
const AXIS_LABEL = { x: 'throughput per GPU, tok/s/GPU', i: 'interactivity, tok/s/user', t: 'P90 TTFT, s' }

/** One decision case's points at their measured values, marked by front membership: filled = measured front, ring = BLIS's. */
export function Front({ c, front }: { c: DecisionCaseView; front: 'XI' | 'XT' | 'IT' }) {
  const W = 760, H = 560, m = { l: 62, r: 14, t: 12, b: 42 }, pw = W - m.l - m.r, ph = H - m.t - m.b
  const ax = FRONT_AXES[front]
  const meas = new Set(c.fronts[front]?.measured ?? []), blis = new Set(c.fronts[front]?.blis ?? [])
  const xs = c.points.map((p) => p.measured[ax.x]), ys = c.points.map((p) => p.measured[ax.y])
  const x0 = Math.log10(Math.min(...xs) / 1.2), x1 = Math.log10(Math.max(...xs) * 1.2)
  const y0 = Math.log10(Math.min(...ys) / 1.2), y1 = Math.log10(Math.max(...ys) * 1.2)
  const X = (v: number) => m.l + ((Math.log10(v) - x0) / (x1 - x0)) * pw
  const Y = (v: number) => (ax.reverseY ? m.t + ((Math.log10(v) - y0) / (y1 - y0)) * ph : m.t + ph - ((Math.log10(v) - y0) / (y1 - y0)) * ph)
  const fN = (v: number) => (v >= 1000 ? `${v / 1000}k` : v < 1 ? String(+v.toFixed(2)) : String(v))
  const order = c.points.map((_, i) => i).sort((a, b) => Number(meas.has(a) || blis.has(a)) - Number(meas.has(b) || blis.has(b)))
  const left = ax.better.endsWith('↖')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="ov-chart" role="img" aria-label="Configurations of one decision case at their measured values, marked by Pareto front membership">
      <g className="ov-axis">
        {ticks125(10 ** x0, 10 ** x1).map((v) => (
          <g key={`x${v}`}>
            <line x1={X(v)} x2={X(v)} y1={m.t} y2={m.t + ph} stroke="var(--ov-grid)" />
            <text x={X(v)} y={m.t + ph + 16} textAnchor="middle">{fN(v)}</text>
          </g>
        ))}
        {ticks125(10 ** y0, 10 ** y1).map((v) => (
          <g key={`y${v}`}>
            <line y1={Y(v)} y2={Y(v)} x1={m.l} x2={m.l + pw} stroke="var(--ov-grid)" />
            <text x={m.l - 7} y={Y(v) + 4} textAnchor="end">{fN(v)}</text>
          </g>
        ))}
        <text x={m.l + pw / 2} y={H - 4} textAnchor="middle" className="t">{AXIS_LABEL[ax.x]} →</text>
        <text x={-(m.t + ph / 2)} y={12} transform="rotate(-90)" textAnchor="middle" className="t">
          {AXIS_LABEL[ax.y]}{ax.reverseY ? ' (lower is better)' : ''} →
        </text>
        <text x={left ? m.l + 8 : W - m.r - 6} y={m.t + 16} textAnchor={left ? 'start' : 'end'} className="t ov-halo">{ax.better}</text>
      </g>
      {order.map((i) => {
        const p = c.points[i]!, x = X(p.measured[ax.x]), y = Y(p.measured[ax.y]), onM = meas.has(i), onB = blis.has(i)
        return (
          <g key={i} className="ov-fpt">
            {!onM && !onB && <circle cx={x} cy={y} r={3.2} fill="var(--line-strong)" />}
            {onB && <circle cx={x} cy={y} r={8} fill="none" stroke="var(--ov-tpot)" strokeWidth={2} />}
            {onM && <circle cx={x} cy={y} r={4.6} fill="var(--ink)" />}
            <circle cx={x} cy={y} r={10} fill="transparent">
              <title>{`${configLabel(p.config)} · c = ${p.conc}\n${Math.round(p.measured.x).toLocaleString('en-US')} tok/s/GPU · ${p.measured.i.toFixed(0)} tok/s/user · TTFT ${(p.measured.t * 1000).toFixed(0)} ms\n${onM ? 'on' : 'off'} the measured front · ${onB ? 'on' : 'off'} BLIS's front`}</title>
            </circle>
          </g>
        )
      })}
    </svg>
  )
}

/** The primer's illustration: A beats B (more than 5% better on both); A and C trade off and form the front. */
export function PrimerABC() {
  const W = 420, H = 210, m = { l: 64, r: 14, t: 14, b: 34 }, pw = W - m.l - m.r, ph = H - m.t - m.b
  const P = { A: [60, 1000], B: [55, 900], C: [40, 1300] } as const
  const X = (v: number) => m.l + ((v - 30) / 40) * pw
  const Y = (v: number) => m.t + ph - ((v - 700) / 700) * ph
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="ov-chart" role="img" aria-label="Illustration: A beats B; A and C trade off and form the front">
      <g className="ov-axis">
        {[40, 50, 60].map((v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={m.t} y2={m.t + ph} stroke="var(--ov-grid)" />
            <text x={X(v)} y={m.t + ph + 15} textAnchor="middle">{v}</text>
          </g>
        ))}
        {[800, 1000, 1200].map((v) => (
          <g key={v}>
            <line y1={Y(v)} y2={Y(v)} x1={m.l} x2={m.l + pw} stroke="var(--ov-grid)" />
            <text x={m.l - 7} y={Y(v) + 4} textAnchor="end">{v.toLocaleString('en-US')}</text>
          </g>
        ))}
        <text x={m.l + pw / 2} y={H - 3} textAnchor="middle" className="t">interactivity, tok/s/user →</text>
        <text x={-(m.t + ph / 2)} y={10} transform="rotate(-90)" textAnchor="middle" className="t">throughput per GPU →</text>
      </g>
      <rect x={m.l} y={Y(P.A[1] / 1.05)} width={X(P.A[0] / 1.05) - m.l} height={m.t + ph - Y(P.A[1] / 1.05)} fill="var(--ov-band)" />
      <text x={m.l + 6} y={m.t + ph - 6} fontSize={10} fill="var(--muted)">A beats anything in here</text>
      <line x1={X(P.A[0])} y1={Y(P.A[1])} x2={X(P.B[0])} y2={Y(P.B[1])} stroke="var(--faint)" strokeDasharray="3 3" />
      {(['A', 'B', 'C'] as const).map((k) => (
        <g key={k} className="ov-anno">
          <circle cx={X(P[k][0])} cy={Y(P[k][1])} r={k === 'B' ? 4 : 6} fill={k === 'B' ? 'var(--line-strong)' : 'var(--ink)'} />
          <text x={X(P[k][0]) + 10} y={Y(P[k][1]) + 4} className="h">{k}</text>
          <text x={X(P[k][0]) + 10} y={Y(P[k][1]) + 18}>{k === 'B' ? 'beaten by A' : k === 'C' ? 'on the front' : ''}</text>
        </g>
      ))}
    </svg>
  )
}
