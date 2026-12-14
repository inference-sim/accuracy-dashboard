/**
 * Client-side aggregation (RFC §4.4 point 1, B3). The precomputed node `metrics` in
 * summary.json are valid only for the unfiltered, on-target tree. The moment a filter (vLLM
 * version, hardware, multi-node, tier) hides some points, every parent aggregate and shape
 * error above them would be stale. So we recompute aggregates from the VISIBLE leaf points —
 * never trusting a stored parent number under a filter.
 *
 * The MAPE/shape arithmetic replicated here is identical to the orchestrator's
 * (orchestrator/build_summary.py) and to cmd/metricscore's simulatedErrors: the documented
 * definition of the numbers. Shape re-anchors both sides at the sweep's lowest surviving
 * concurrency and excludes the anchor; every level averages |individual point errors|, never
 * child-node means.
 */
import { TOO_FEW } from './types'
import type { Fidelity, LegacyPointIdentity, Metric, MetricBlock, MetricBlockPair, PointIdentity, PointNode, Summary, TierKey, UnitIdentity } from './types'
import type { FigureMode } from './route'

/** A leaf point flattened out of the tree with its full ancestry, for filtering + regrouping. */
export interface FlatPoint {
  model: string
  modelVllm: string | null
  workloadLabel: string
  isl: number | null
  osl: number | null
  gpu: string
  precision: string | null
  framework: string
  engineVersion: string | null
  isMultinode: boolean
  topoLabel: string
  parallelism: Record<string, number>
  serving: string | null
  specMethod: string | null
  concurrency: number
  tier: TierKey
  measTtftMs: number | null
  measTpotMs: number | null
  predTtftMs: number | null
  predTpotMs: number | null
  errTtft: number | null
  errTpot: number | null
  shapeTtft: number | null
  shapeTpot: number | null
  /** v7 (#251): throughput per GPU, tokens per second per GPU, and its error and shape; null before v7 or where absent. */
  measTput?: number | null
  predTput?: number | null
  errTput?: number | null
  shapeTput?: number | null
  shapeReason: string | null
  /** Stable identity across snapshots for row-select + same-points work. */
  sweepKey: string
  /** v2 only: when the point was measured, and what the run did versus what BLIS was given. */
  measuredDate?: string
  /** v2: the point's contract id, stable across BLIS releases and catalog changes. */
  pointId?: string
  /** v2: the InferenceX sweep the point belongs to (its trend's curve). */
  sweepId?: string
  /** v2: the InferenceX runs this measurement averages, when there was more than one. */
  repeats?: PointNode['repeats']
  fidelity?: Fidelity
  /** v2 and v3: the point's identity, from which its role key (COV-13) is read. */
  identity?: PointIdentity
}

/**
 * The point's role key (design Table 1.4): one deployment under one benchmark type, however many
 * concurrencies, dates or runs measured it. A snapshot published before unit ids names the
 * configuration `recipe`; a v1 point has no identity and its deployment stands in.
 */
export function roleKeyOf(p: FlatPoint): string {
  const id = p.identity
  if (!id) return `${p.sweepKey}|${p.engineVersion ?? ''}`
  const unit = id as Partial<UnitIdentity>
  const legacy = id as Partial<LegacyPointIdentity>
  return [
    unit.source ?? 'inferencex', id.model, id.hardware, id.precision, id.framework, id.benchmark_type,
    unit.configuration_hash ?? legacy.recipe ?? '',
  ].join('|')
}

export function countRoleKeys(points: FlatPoint[]): number {
  return new Set(points.map(roleKeyOf)).size
}

/** Flatten the whole matrix into leaf points carrying their ancestry. `mode` ('run', reading a
 *  point's predicted/error_pct, or 'estimate', reading its estimate/estimate_error_pct - see
 *  types.ts PointNode) is route.ts's FigureMode. Everything downstream (aggregate, tree,
 *  PointsTable, Compare) reads only predTtftMs/predTpotMs/errTtft/errTpot, so swapping the
 *  source here is the one place a mode toggle has to touch. */
export function flattenPoints(summary: Summary, mode: FigureMode = 'run'): FlatPoint[] {
  const out: FlatPoint[] = []
  for (const m of summary.matrix) {
    for (const w of m.rows) {
      for (const g of w.rows) {
        for (const t of g.rows) {
          for (const p of t.rows) {
            const figure = mode === 'estimate' ? p.estimate : p.predicted
            const errorPct = mode === 'estimate' ? p.estimate_error_pct : p.error_pct
            out.push({
              model: m.model,
              modelVllm: m.vllm_version,
              workloadLabel: w.label,
              isl: w.isl,
              osl: w.osl,
              gpu: g.label,
              // The deployment's own precision: one GPU can serve runs at two precisions.
              precision: t.precision ?? g.precision,
              framework: t.framework,
              engineVersion: t.engine_version,
              isMultinode: t.is_multinode,
              topoLabel: t.label,
              parallelism: t.parallelism,
              serving: t.serving,
              specMethod: t.spec_method,
              concurrency: p.concurrency,
              tier: p.tier,
              measTtftMs: p.measured?.ttft_ms ?? null,
              measTpotMs: p.measured?.tpot_ms ?? null,
              predTtftMs: figure?.ttft_ms ?? null,
              predTpotMs: figure?.tpot_ms ?? null,
              errTtft: errorPct?.ttft ?? null,
              errTpot: errorPct?.tpot ?? null,
              shapeTtft: (mode === 'estimate' ? p.estimate_shape?.ttft : p.shape?.ttft) ?? null,
              shapeTpot: (mode === 'estimate' ? p.estimate_shape?.tpot : p.shape?.tpot) ?? null,
              measTput: p.measured?.tput_per_gpu ?? null,
              predTput: figure?.tput_per_gpu ?? null,
              errTput: errorPct?.tput ?? null,
              shapeTput: (mode === 'estimate' ? p.estimate_shape?.tput : p.shape?.tput) ?? null,
              shapeReason: (mode === 'estimate' ? p.estimate_shape_reason : p.shape_reason) ?? null,
              sweepKey: `${m.model}|${w.label}|${g.label}|${t.label}`,
              ...(p.measured_date ? { measuredDate: p.measured_date } : {}),
              ...(p.point_id ? { pointId: p.point_id } : {}),
              ...(p.sweep_id ? { sweepId: p.sweep_id } : {}),
              ...(p.repeats ? { repeats: p.repeats } : {}),
              ...(p.fidelity ? { fidelity: p.fidelity } : {}),
              ...(p.identity ? { identity: p.identity } : {}),
            })
          }
        }
      }
    }
  }
  return out
}

/** Whether any point of `summary` carries a blis estimate figure (so the toggle can be hidden
 *  or disabled when there is nothing to show). */
export function hasAnyEstimate(summary: Summary): boolean {
  return summary.matrix.some((m) =>
    m.rows.some((w) => w.rows.some((g) => g.rows.some((t) => t.rows.some((p) => p.estimate != null)))),
  )
}

/**
 * The live view's points: for each config, only its newest measurement (Discussion #15, Decided:
 * "the live view shows the latest result per config"). A config is one deployment (sweepKey:
 * model|workload|gpu|topoLabel) at one concurrency — the same identity the orchestrator keys on,
 * minus the measurement date. Older measurements stay in each snapshot and in Compare (which
 * flattens independently and never calls this), so release-over-release diffs still see every
 * measurement; only the single-run Overview is deduped.
 *
 * Newest is by measuredDate, ties broken by pointId, matching the orchestrator's latest_per_config
 * so the UI and the store never disagree. A point with no measuredDate (a v1 dump snapshot) has no
 * date to dedupe on, so v1 points pass through untouched.
 */
export function latestPerConfig(points: FlatPoint[]): FlatPoint[] {
  const newest = new Map<string, FlatPoint>()
  const passthrough: FlatPoint[] = []
  for (const p of points) {
    if (p.measuredDate == null) {
      passthrough.push(p) // v1: no date to dedupe on
      continue
    }
    const key = `${p.sweepKey}|${p.concurrency}`
    const cur = newest.get(key)
    if (cur == null || supersedes(p, cur)) newest.set(key, p)
  }
  return [...passthrough, ...newest.values()]
}

/** `a` is a later (or tie-break-higher) measurement of the same config than `b`. */
function supersedes(a: FlatPoint, b: FlatPoint): boolean {
  const ad = a.measuredDate ?? ''
  const bd = b.measuredDate ?? ''
  if (ad !== bd) return ad > bd
  return (a.pointId ?? '') > (b.pointId ?? '')
}

function meanAbs(points: FlatPoint[], pick: (p: FlatPoint) => number | null): { mean: number | null; n: number; keys: number } {
  let acc = 0
  let n = 0
  const keys = new Set<string>()
  for (const p of points) {
    const v = pick(p)
    if (v != null && Number.isFinite(v)) {
      acc += Math.abs(v)
      n++
      keys.add(roleKeyOf(p))
    }
  }
  return n > 0 ? { mean: acc / n, n, keys: keys.size } : { mean: null, n: 0, keys: 0 }
}

/** A metricBlock recomputed from a flat list of points, for one tier. */
export function aggregate(points: FlatPoint[], tier: TierKey, minPoints = 0): MetricBlock {
  const scoped = tier === 'measured_or_resolved' ? points.filter((p) => p.tier === 'measured_or_resolved') : points
  const mapeTtft = meanAbs(scoped, (p) => p.errTtft)
  const mapeTpot = meanAbs(scoped, (p) => p.errTpot)
  const shapeTtft = meanAbs(scoped, (p) => p.shapeTtft)
  const shapeTpot = meanAbs(scoped, (p) => p.shapeTpot)
  // v3 (COV-11, COV-13): a mean over fewer than minPoints role keys is "too few points", never a
  // number; many points of one deployment are one role key. minPoints is 0 for v1 and v2, whose
  // figures render as they always have.
  const fig = (r: { mean: number | null; keys: number }) => (r.keys > 0 && r.keys < minPoints ? TOO_FEW : r.mean)
  // Throughput per GPU (#251) joins the block only where some point carries it, so a block over points from before summary v7
  // is exactly what it was; `n` and `roleKeys` are then the larger over the three, as the summary's own blocks state them.
  if (!hasTput(scoped)) {
    return {
      mape: {
        ttft: fig(mapeTtft), tpot: fig(mapeTpot), n: Math.max(mapeTtft.n, mapeTpot.n),
        roleKeys: Math.max(mapeTtft.keys, mapeTpot.keys),
      },
      shape: {
        ttft: fig(shapeTtft), tpot: fig(shapeTpot), n: Math.max(shapeTtft.n, shapeTpot.n),
        roleKeys: Math.max(shapeTtft.keys, shapeTpot.keys),
      },
    }
  }
  const mapeTput = meanAbs(scoped, (p) => p.errTput ?? null)
  const shapeTput = meanAbs(scoped, (p) => p.shapeTput ?? null)
  return {
    mape: {
      ttft: fig(mapeTtft), tpot: fig(mapeTpot), tput: fig(mapeTput), n: Math.max(mapeTtft.n, mapeTpot.n, mapeTput.n),
      roleKeys: Math.max(mapeTtft.keys, mapeTpot.keys, mapeTput.keys),
    },
    shape: {
      ttft: fig(shapeTtft), tpot: fig(shapeTpot), tput: fig(shapeTput), n: Math.max(shapeTtft.n, shapeTpot.n, shapeTput.n),
      roleKeys: Math.max(shapeTtft.keys, shapeTpot.keys, shapeTput.keys),
    },
  }
}

/** Whether any of `points` carries a throughput per GPU figure (summary v7, #251): the Details tab shows its columns only then. */
export function hasTput(points: FlatPoint[]): boolean {
  return points.some((p) => p.errTput != null || p.shapeTput != null)
}

/** A figure for arithmetic: a number, or null when it is missing or "too few points" (COV-11). */
export function figureValue(v: number | null | typeof TOO_FEW): number | null {
  return v === TOO_FEW ? null : v
}

export function aggregatePair(points: FlatPoint[], minPoints = 0): MetricBlockPair {
  return {
    measured_or_resolved: aggregate(points, 'measured_or_resolved', minPoints),
    all: aggregate(points, 'all', minPoints),
  }
}

/**
 * Per-point identity that is stable ACROSS snapshots, for the A-vs-B compare view (RFC discussion
 * #2 point 3). `sweepKey` (model|workload|gpu|topoLabel) identifies the topology; concurrency +
 * engineVersion pin the individual point within it (concurrency alone collides across vLLM builds —
 * see PointsTable). Two runs' points are "the same point" iff this key matches.
 */
export function pointKey(p: FlatPoint): string {
  // A v2 point carries its contract id (CONTRACT.md: Compare intersects on point_id), which no
  // display label can collide on. Older v2 points without one fall back to the label key with
  // their date (a later measurement of the same recipe is a different point); v1 points carry
  // neither and keep their key unchanged.
  if (p.pointId) return p.pointId
  const base = `${p.sweepKey}|${p.concurrency}|${p.engineVersion ?? ''}`
  return p.measuredDate ? `${base}|${p.measuredDate}` : base
}

/**
 * The points scored by BOTH runs (strict intersection), returned as aligned pairs. A point is
 * "scored" iff it has at least one non-null error metric. Points present in only one run are
 * dropped — the compare Δ is defined only over the shared set (RFC discussion #2 point 3). Returns
 * also the only-in-A / only-in-B counts so coverage drift can be surfaced.
 */
export interface PointPair {
  key: string
  a: FlatPoint
  b: FlatPoint
}
export function intersectByKey(
  aPoints: FlatPoint[],
  bPoints: FlatPoint[],
): { pairs: PointPair[]; onlyA: number; onlyB: number } {
  const scored = (p: FlatPoint) => p.errTtft != null || p.errTpot != null
  const bByKey = new Map<string, FlatPoint>()
  for (const p of bPoints) if (scored(p)) bByKey.set(pointKey(p), p)
  const aByKey = new Map<string, FlatPoint>()
  for (const p of aPoints) if (scored(p)) aByKey.set(pointKey(p), p)
  const pairs: PointPair[] = []
  for (const [key, a] of aByKey) {
    const b = bByKey.get(key)
    if (b) pairs.push({ key, a, b })
  }
  const sharedKeys = new Set(pairs.map((x) => x.key))
  let onlyA = 0
  for (const k of aByKey.keys()) if (!sharedKeys.has(k)) onlyA++
  let onlyB = 0
  for (const k of bByKey.keys()) if (!sharedKeys.has(k)) onlyB++
  return { pairs, onlyA, onlyB }
}

export const METRICS: Metric[] = ['ttft', 'tpot']
