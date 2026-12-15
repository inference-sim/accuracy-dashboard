/**
 * The Overview's data (data/latest/overview.json, schemas/overview.v2.json, orchestrator/build_overview.py) and the figures the
 * Overview computes from it. The file holds per-point values and no aggregate: every figure here is the mean over the points in
 * view, withheld under `min_points` role keys as the Details tables withhold theirs (COV-13), so a filter never shows a stale
 * number. The headline counts runs: a folded repeat's row is replaced by its runs (`repeat_runs`), as the summary's headline is.
 */
export const OVERVIEW_URL = 'data/latest/overview.json'
export const OVERVIEW_FORMAT = 'overview-3'

const COLUMNS_V1 = [
  'model', 'workload', 'gpu', 'topology', 'sweep', 'role_key', 'concurrency', 'measured_date', 'latest', 'grade', 'tier',
  'measured_ttft_ms', 'measured_tpot_ms',
  'predicted_ttft_ms', 'predicted_tpot_ms', 'error_ttft_pct', 'error_tpot_pct', 'shape_ttft', 'shape_tpot', 'shape_reason',
] as const
const RUN_COLUMNS_V1 = ['row', 'point_id', 'role_key', 'measured_ttft_ms', 'measured_tpot_ms', 'error_ttft_pct', 'error_tpot_pct'] as const
/** overview-3 (what this build writes) is overview-1 plus throughput per GPU (#251): four point columns and two run columns
 *  appended after v1's. blis estimate was removed (inference-sim#3026), so overview-3 carries no estimate columns; overview-1
 *  and overview-2 (both written with estimate columns) stay readable through the legacy lists below. */
export const COLUMNS = [
  ...COLUMNS_V1,
  'measured_tput_per_gpu', 'predicted_tput_per_gpu', 'error_tput_pct', 'shape_tput',
] as const
export const RUN_COLUMNS = [...RUN_COLUMNS_V1, 'measured_tput_per_gpu', 'error_tput_pct'] as const

/** Legacy point columns, kept only so an overview-1 or overview-2 file written before inference-sim#3026 (both carry blis
 *  estimate's columns) still passes validateOverview and renders. The reader looks every column up by name from the file's own
 *  list, so the estimate columns these carry are harmlessly skipped. Do not reorder: these must byte-match the column lists
 *  origin/main's overview.ts published as overview-1 (COLUMNS_V1) and overview-2 (COLUMNS). */
const LEGACY_COLUMNS_OVERVIEW_1 = [
  'model', 'workload', 'gpu', 'topology', 'sweep', 'role_key', 'concurrency', 'measured_date', 'latest', 'grade', 'tier',
  'measured_ttft_ms', 'measured_tpot_ms',
  'predicted_ttft_ms', 'predicted_tpot_ms', 'error_ttft_pct', 'error_tpot_pct', 'shape_ttft', 'shape_tpot', 'shape_reason',
  'estimate_ttft_ms', 'estimate_tpot_ms', 'estimate_error_ttft_pct', 'estimate_error_tpot_pct',
  'estimate_shape_ttft', 'estimate_shape_tpot', 'estimate_shape_reason',
] as const
const LEGACY_COLUMNS_OVERVIEW_2 = [
  ...LEGACY_COLUMNS_OVERVIEW_1,
  'measured_tput_per_gpu', 'predicted_tput_per_gpu', 'error_tput_pct', 'shape_tput',
  'estimate_tput_per_gpu', 'estimate_error_tput_pct', 'estimate_shape_tput',
] as const
/** The formats this build reads, with their columns. An overview-1 file (published before #251) has no throughput, and both
 *  overview-1 and overview-2 carry blis estimate's columns (dropped in overview-3, inference-sim#3026). A column a format
 *  lacks reads as absent, never as zero, so a legacy file's missing figures are blank while its TTFT and TPOT are unchanged. */
const FORMATS: Record<string, { columns: readonly string[]; runColumns: readonly string[] }> = {
  'overview-1': { columns: LEGACY_COLUMNS_OVERVIEW_1, runColumns: RUN_COLUMNS_V1 },
  'overview-2': { columns: LEGACY_COLUMNS_OVERVIEW_2, runColumns: RUN_COLUMNS },
  'overview-3': { columns: COLUMNS, runColumns: RUN_COLUMNS },
}

/** TTFT and TPOT are latencies in milliseconds; tput is throughput per GPU, prompt plus output tokens per second over every GPU
 *  of the deployment (InferenceX's tput_per_gpu). Its error and shape are percent like the latencies'. */
export type Metric = 'ttft' | 'tpot' | 'tput'
export const METRICS: readonly Metric[] = ['ttft', 'tpot', 'tput']
type Cell = number | string | boolean | null

export interface Topology {
  label: string
  framework: string | null
  engine_version: string | null
  precision: string | null
  parallelism: Record<string, number> | null
  serving: string | null
  spec_method: string | null
}

export interface DecisionCaseView {
  key: string
  model: string
  chip: string
  precision: string
  isl: number
  osl: number
  points: { config: string; conc: number; measured: { x: number; i: number; t: number }; predicted: { x: number; i: number; t: number } | null }[]
  fronts: Record<string, Record<string, number[]>>
}

export interface DescriptiveBlock { mean: number; lo: number; hi: number; n_groups: number; n_cases: number }

export interface OverviewDoc {
  format: string
  summary: { snapshot_id: string | null; generated_at: string | null; schema_version: number | null; sha256: string }
  /** The GitHub Actions run that built the file, when the build was given it (build_overview.py --run-url). */
  run?: { url: string }
  provenance: Record<string, unknown> | null
  min_points: number | null
  coverage: { points: number | null; graded: number | null; not_scored: number | null; repeat_runs_folded: number }
  point_set: { rule: string; points: number; multinode_left_out: number; superseded: number }
  models: { model: string; vllm_version: string | null }[]
  workloads: { label: string; isl: number | null; osl: number | null }[]
  gpus: { label: string }[]
  topologies: Topology[]
  sweeps: (string | null)[]
  role_keys: Record<string, string | null>[]
  columns: string[]
  points: Cell[][]
  run_columns: string[]
  repeat_runs: Cell[][]
  decisions?: {
    epsilon: number
    min_groups: number
    counts: { cases: number; groups: number; points: number }
    order_descriptive?: Record<string, Record<string, DescriptiveBlock & { pairs: number; correct: number }>>
    pooled_descriptive?: Record<string, Record<string, Partial<Record<'f1' | 'distance', DescriptiveBlock>>>>
    cases?: DecisionCaseView[]
  }
}

export class OverviewLoadError extends Error {}
export class OverviewNotPublished extends OverviewLoadError {}

/** Types and shape only; a malformed file fails here, loud, never as a blank chart. */
export function validateOverview(raw: unknown): OverviewDoc {
  if (raw == null || typeof raw !== 'object') throw new OverviewLoadError('overview.json is not a JSON object')
  const d = raw as Record<string, unknown>
  const fmt = typeof d.format === 'string' ? FORMATS[d.format] : undefined
  if (!fmt) throw new OverviewLoadError(`overview.json format is ${JSON.stringify(d.format)}, this build renders ${Object.keys(FORMATS).join(' and ')}`)
  for (const k of ['summary', 'coverage', 'point_set', 'models', 'workloads', 'gpus', 'topologies', 'sweeps', 'role_keys', 'columns', 'points', 'run_columns', 'repeat_runs']) {
    if (!(k in d)) throw new OverviewLoadError(`overview.json lacks "${k}"`)
  }
  if (JSON.stringify(d.columns) !== JSON.stringify(fmt.columns)) throw new OverviewLoadError('overview.json has columns this build does not read')
  if (JSON.stringify(d.run_columns) !== JSON.stringify(fmt.runColumns)) throw new OverviewLoadError('overview.json has run columns this build does not read')
  const pts = d.points as unknown[]
  if (!Array.isArray(pts) || pts.some((r) => !Array.isArray(r) || r.length !== fmt.columns.length)) {
    throw new OverviewLoadError('overview.json has a point row of the wrong length')
  }
  return raw as OverviewDoc
}

export async function fetchOverview(fetcher: typeof fetch = fetch, url: string = OVERVIEW_URL): Promise<OverviewDoc> {
  const r = await fetcher(url, { cache: 'no-cache' })
  if (!r.ok) throw new OverviewNotPublished(`${url} answered ${r.status}: the Overview's data is not published for this site yet`)
  let raw: unknown
  try {
    raw = await r.json()
  } catch {
    throw new OverviewNotPublished(`${url} is not JSON: the Overview's data is not published for this site yet`)
  }
  return validateOverview(raw)
}

export function shouldFetchOverview(view: string, doc: OverviewDoc | null, error: string | null, inBrowser: boolean): boolean {
  return view === 'overview' && doc == null && error == null && inBrowser
}

// ------------------------------------------------------------------ points

type Col = (typeof COLUMNS)[number]
type RunCol = (typeof RUN_COLUMNS)[number]

/** One point of the Overview, read from a row. `runs` holds a folded repeat's runs, else is empty. */
export interface OvPoint {
  row: number
  model: number
  workload: number
  gpu: number
  topology: number
  sweep: number
  roleKey: number | null
  concurrency: number
  measuredDate: string | null
  latest: boolean
  grade: string
  measured: Record<Metric, number | null>
  run: { pred: Record<Metric, number | null>; err: Record<Metric, number | null>; shape: Record<Metric, number | null>; shapeReason: string | null }
  runs: { roleKey: number | null; err: Record<Metric, number | null> }[]
}

const num = (v: Cell): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null)
const str = (v: Cell): string | null => (typeof v === 'string' ? v : null)

export function pointsOf(doc: OverviewDoc): OvPoint[] {
  // Columns by name, from the file's own list (validateOverview checked it is a format's), so a column the format lacks is null.
  const ci = new Map(doc.columns.map((c, i) => [c, i]))
  const ri = new Map(doc.run_columns.map((c, i) => [c, i]))
  const runs = new Map<number, OvPoint['runs']>()
  for (const cells of doc.repeat_runs) {
    const r = (k: RunCol): Cell => { const i = ri.get(k); return i == null ? null : (cells[i] ?? null) }
    const row = (r('row') ?? -1) as number
    const list = runs.get(row) ?? []
    list.push({ roleKey: num(r('role_key')), err: { ttft: num(r('error_ttft_pct')), tpot: num(r('error_tpot_pct')), tput: num(r('error_tput_pct')) } })
    runs.set(row, list)
  }
  return doc.points.map((cells, row) => {
    const r = (k: Col): Cell => { const i = ci.get(k); return i == null ? null : (cells[i] ?? null) }
    return {
    row,
    model: r('model') as number,
    workload: r('workload') as number,
    gpu: r('gpu') as number,
    topology: r('topology') as number,
    sweep: r('sweep') as number,
    roleKey: num(r('role_key')),
    concurrency: r('concurrency') as number,
    measuredDate: str(r('measured_date')),
    latest: r('latest') === true,
    grade: String(r('grade')),
    measured: { ttft: num(r('measured_ttft_ms')), tpot: num(r('measured_tpot_ms')), tput: num(r('measured_tput_per_gpu')) },
    run: {
      pred: { ttft: num(r('predicted_ttft_ms')), tpot: num(r('predicted_tpot_ms')), tput: num(r('predicted_tput_per_gpu')) },
      err: { ttft: num(r('error_ttft_pct')), tpot: num(r('error_tpot_pct')), tput: num(r('error_tput_pct')) },
      shape: { ttft: num(r('shape_ttft')), tpot: num(r('shape_tpot')), tput: num(r('shape_tput')) },
      shapeReason: str(r('shape_reason')),
    },
    runs: runs.get(row) ?? [],
  }
  })
}

// ------------------------------------------------------------------ aggregation

export const TOO_FEW = 'too few' as const
export type Figure = number | typeof TOO_FEW | null

export interface MetricFigures {
  /** mean |signed error|, percent */
  mape: Figure
  /** mean |shape error| over the points that have one, percent; withheld under the role keys of those points */
  shape: Figure
  /** share of points within +-20 percent, percent */
  within20: Figure
  n: number
  nShape: number
  roleKeys: number
}

/**
 * The figures of `points` for one metric. `byRun` counts a folded repeat's runs instead of its row (the headline's
 * rule); the tables and groups count rows, as the summary's tree does. A figure over fewer than `minRoleKeys` role keys is
 * TOO_FEW; a figure over no point is null.
 */
export function figures(points: OvPoint[], metric: Metric, minRoleKeys: number, byRun = false): MetricFigures {
  let acc = 0, n = 0, within = 0, sacc = 0, sn = 0
  // Each figure is gated on its own role keys, as aggregate.ts meanAbs counts them: the shape's are those of the points that
  // have a shape, which can be fewer than those that have an error.
  const keys = new Set<number>(), shapeKeys = new Set<number>()
  for (const p of points) {
    const f = p.run
    const errs: { e: number | null; k: number | null }[] =
      byRun && p.runs.length ? p.runs.map((r) => ({ e: r.err[metric], k: r.roleKey })) : [{ e: f.err[metric], k: p.roleKey }]
    for (const { e, k } of errs) {
      if (e == null) continue
      acc += Math.abs(e)
      n++
      if (Math.abs(e) <= 20) within++
      if (k != null) keys.add(k)
    }
    const s = f.shape[metric]
    if (s != null) {
      sacc += Math.abs(s)
      sn++
      if (p.roleKey != null) shapeKeys.add(p.roleKey)
    }
  }
  const gate = (v: number | null, k: Set<number> = keys): Figure => (v == null ? null : k.size < minRoleKeys ? TOO_FEW : v)
  return {
    mape: gate(n ? acc / n : null),
    shape: gate(sn ? sacc / sn : null, shapeKeys),
    within20: gate(n ? (100 * within) / n : null),
    n,
    nShape: sn,
    roleKeys: keys.size,
  }
}

/** Points grouped by a key, largest group first. */
export function groupBy<K>(points: OvPoint[], key: (p: OvPoint) => K): [K, OvPoint[]][] {
  const m = new Map<K, OvPoint[]>()
  for (const p of points) {
    const k = key(p)
    const list = m.get(k)
    if (list) list.push(p)
    else m.set(k, [p])
  }
  return [...m.entries()].sort((a, b) => b[1].length - a[1].length)
}

// ------------------------------------------------------------------ configuration selection

export const FRONTS = ['XI', 'XT', 'IT', 'XIT'] as const
export const FRONT_NAMES: Record<(typeof FRONTS)[number], string> = {
  XI: 'Throughput vs. interactivity',
  XT: 'Throughput vs. TTFT',
  IT: 'Interactivity vs. TTFT',
  XIT: 'All three together',
}

/** The pooled ε-dominance agreement over the four fronts (BLIS alone), from the summary's descriptive configuration order. */
export function pooledOrder(doc: OverviewDoc): { share: number; correct: number; pairs: number } | null {
  const od = doc.decisions?.order_descriptive?.blis
  if (!od) return null
  let correct = 0, pairs = 0
  for (const f of FRONTS) {
    const b = od[f]
    if (b) {
      correct += b.correct
      pairs += b.pairs
    }
  }
  return pairs ? { share: correct / pairs, correct, pairs } : null
}

/** The mean over the fronts that have it of a descriptive pooled grade (BLIS alone), or null when none has. */
export function meanDescriptive(doc: OverviewDoc, grade: 'f1' | 'distance'): number | null {
  const pd = doc.decisions?.pooled_descriptive?.blis
  if (!pd) return null
  const vals = FRONTS.map((f) => pd[f]?.[grade]?.mean).filter((v): v is number => typeof v === 'number')
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null
}

/** A front distance (log units) as the percentage shortfall it stands for. */
export const gapPercent = (d: number) => (Math.exp(Math.max(0, d)) - 1) * 100

/** A readable configuration label: "vllm|tp8ep8dpa|mtp" -> "TP8 · EP8 · DP attention · MTP". */
export function configLabel(config: string): string {
  const parts = config.split('|').slice(1)
  const m = /^tp(\d+)(?:ep(\d+))?(dpa)?/.exec(parts[0] ?? '')
  if (!m) return config
  let s = `TP${m[1]}`
  if (m[2] && m[2] !== '1') s += ` · EP${m[2]}`
  if (m[3]) s += ' · DP attention'
  if (parts.slice(1).includes('mtp')) s += ' · MTP'
  return s
}
