/**
 * Load and validate the published snapshots. The site and its data ship on one Pages branch
 * (RFC §4.2), so these are plain same-origin fetches. Validation is loud, never a silent
 * fallback: a wrong schema_version or a malformed body throws with a clear message, which the
 * ErrorBoundary renders verbatim rather than letting the page show NaN/blank (RFC B1/C3).
 *
 * data/index.json lists every retained nightly run (newest first) so the run-picker can let a
 * user view an older run's full results (no re-run, just that snapshot's data), or pick a second
 * run for the explicit A-vs-B Compare view (RFC discussion #2 point 3).
 */
import { expandInterned } from './interned'
import { DECISION_FRONTS, DECISION_GRADES, hasV3Shape, type Summary } from './types'

export class SummaryLoadError extends Error {}

/** The summary versions this build renders. Version 5 is version 3 plus the optional `decisions`
 *  block; version 7 adds throughput per GPU (`tput`) beside TTFT and TPOT, shown wherever the tabs show the latencies (#251);
 *  version 8 removes the fitted decision stage from `decisions` (only `blis` is graded). Earlier versions are kept here so
 *  snapshots published at them still load. */
export const ACCEPTED_SCHEMA_VERSIONS: readonly unknown[] = [1, 2, 3, 5, 6, 7, 8]

/** The current snapshot (CI keeps data/latest/ pointing at the newest run). */
export const SUMMARY_URL = 'data/latest/summary.json'
/** The manifest of retained runs for the picker. */
export const INDEX_URL = 'data/index.json'

/** One retained run, as listed in data/index.json. */
export interface RunRef {
  snapshot_id: string
  generated_at: string | null
  blis_release: string | null
  ix_release: string | null
  /** Which ingest produced the run: 'api' (the live InferenceX API) or 'db-dump' (the legacy
   *  weekly dump). The picker labels a run · API / · dump from this, and Compare refuses to diff
   *  across ingests. Absent on an index published before the field existed → treated as 'db-dump'. */
  ingest?: 'api' | 'db-dump'
  /** path relative to data/ for this run's summary.json */
  path: string
}

export interface RunIndex {
  schema_version: 1
  latest: string | null
  /** How many API-release snapshots the index keeps (#15's count-based last-5 rule). */
  keep_api?: number
  /** Legacy: the old dump pipeline's single day-based retention. Kept optional so an old index
   *  still loads; the new index is count-based (keep_api). */
  retention_days?: number
  runs: RunRef[]
}

export function validateSummary(raw: unknown): Summary {
  if (raw == null || typeof raw !== 'object') {
    throw new SummaryLoadError('summary.json is not a JSON object')
  }
  try {
    expandInterned(raw)
  } catch (e) {
    throw new SummaryLoadError(`summary.json: ${(e as Error).message}`)
  }
  const doc = raw as Record<string, unknown>
  if (!ACCEPTED_SCHEMA_VERSIONS.includes(doc.schema_version)) {
    throw new SummaryLoadError(
      `summary.json schema_version is ${JSON.stringify(doc.schema_version)}, this build renders versions ${ACCEPTED_SCHEMA_VERSIONS.join(', ')}`,
    )
  }
  const version = doc.schema_version as number
  const v3 = hasV3Shape({ schema_version: version })
  for (const key of ['snapshot_id', 'provenance', 'coverage', 'totals', 'matrix']) {
    if (!(key in doc)) throw new SummaryLoadError(`summary.json is missing required field "${key}"`)
  }
  if (!Array.isArray(doc.matrix)) {
    throw new SummaryLoadError('summary.json "matrix" is not an array')
  }
  // Validate NESTED shape, not just top-level keys (PR #3 review UI-b). The rail dereferences
  // provenance.blis.* and provenance.ground_truth.*; a summary with `provenance` present but those
  // sub-objects missing used to pass here and then throw during render → a blank page outside the
  // ErrorBoundary. Fail loud HERE instead, so the load-error view renders the message verbatim.
  const obj = (v: unknown, path: string): Record<string, unknown> => {
    if (v == null || typeof v !== 'object' || Array.isArray(v)) {
      throw new SummaryLoadError(`summary.json "${path}" is missing or not an object`)
    }
    return v as Record<string, unknown>
  }
  const need = (o: Record<string, unknown>, keys: string[], path: string) => {
    for (const k of keys) if (!(k in o)) throw new SummaryLoadError(`summary.json "${path}.${k}" is missing`)
  }
  const prov = obj(doc.provenance, 'provenance')
  need(obj(prov.blis, 'provenance.blis'), ['release', 'commit_sha', 'catalog', 'registry', 'extractor_version'], 'provenance.blis')
  const gtObj = obj(prov.ground_truth, 'provenance.ground_truth')
  need(gtObj, ['source', 'release_tag', 'measurement_sha256'], 'provenance.ground_truth')
  if ('sources' in gtObj) {
    // Optional per-source dates. Checked here so a malformed entry fails loud instead of throwing in the rail.
    if (!Array.isArray(gtObj.sources)) throw new SummaryLoadError('summary.json "provenance.ground_truth.sources" is not an array')
    gtObj.sources.forEach((s, i) => {
      const path = `provenance.ground_truth.sources[${i}]`
      need(obj(s, path), ['id', 'ref', 'measurement_date_from', 'measurement_date_through', 'pulled_at'], path)
    })
  }
  const totals = obj(doc.totals, 'totals')
  for (const tier of ['measured_or_resolved', 'all']) obj(totals[tier], `totals.${tier}`)
  need(obj(doc.coverage, 'coverage'), v3 ? ['points', 'graded', 'not_scored', 'failed'] : ['scored', 'not_scored'], 'coverage')
  if (version >= 2) {
    // v2 (#30): every point carries its identity and fidelity record, and the snapshot says it
    // came from the API ingest. v3 adds a grade on every record and the headline over the graded
    // points. Checked here so a half-v2 or half-v3 file fails loud, not mid-render.
    const v = `v${version}`
    if (prov.ingest !== 'api') throw new SummaryLoadError(`summary.json ${v} "provenance.ingest" is not "api"`)
    if (!Array.isArray(doc.not_scored)) throw new SummaryLoadError(`summary.json ${v} "not_scored" is not an array`)
    if (v3) {
      const h = obj(doc.headline, 'headline')
      need(h, ['points', 'graded', 'headline', 'grades'], 'headline')
      for (const g of ['G1', 'G2', 'G3', 'G4']) obj((h.grades as Record<string, unknown>)[g], `headline.grades.${g}`)
    }
    type Rows = { rows?: Rows[] } & Record<string, unknown>
    for (const m of doc.matrix as Rows[]) {
      for (const w of m.rows ?? []) for (const g of w.rows ?? []) for (const t of g.rows ?? []) for (const p of t.rows ?? []) {
        for (const k of ['point_id', 'identity', 'measured_date', 'fidelity']) {
          if (!(k in p)) throw new SummaryLoadError(`summary.json ${v} point is missing "${k}"`)
        }
        if (v3 && !('grade' in (p.fidelity as Record<string, unknown>))) {
          throw new SummaryLoadError(`summary.json ${v} point is missing "fidelity.grade"`)
        }
      }
    }
  }
  if ('decisions' in doc && doc.decisions !== undefined) validateDecisions(doc.decisions, obj, need)
  return doc as unknown as Summary
}

/** The `decisions` block: types only. A malformed one fails here, loud, never as a blank table. */
function validateDecisions(
  raw: unknown,
  obj: (v: unknown, path: string) => Record<string, unknown>,
  need: (o: Record<string, unknown>, keys: string[], path: string) => void,
): void {
  const bad = (path: string, what: string): never => {
    throw new SummaryLoadError(`summary.json "${path}" ${what}`)
  }
  const num = (v: unknown, path: string, nullable = false) => {
    if (v === null && nullable) return
    if (typeof v !== 'number' || !Number.isFinite(v)) bad(path, nullable ? 'is not a number or null' : 'is not a number')
  }
  const d = obj(raw, 'decisions')
  // The fitted decision stage (the removed `blis front` command) is gone: no `stage` variant and no `artifact`. An older
  // snapshot may still carry both; they are ignored here and by the page, which renders `blis` alone.
  need(d, ['schema', 'epsilon', 'min_groups', 'case_rule', 'counts', 'variants'], 'decisions')
  for (const k of ['schema', 'epsilon', 'min_groups']) num(d[k], `decisions.${k}`)
  const rule = obj(d.case_rule, 'decisions.case_rule')
  for (const k of ['min_configs', 'min_concurrencies']) num(rule[k], `decisions.case_rule.${k}`)
  const counts = obj(d.counts, 'decisions.counts')
  for (const k of ['cases', 'groups', 'points']) num(counts[k], `decisions.counts.${k}`)
  validateVariants(obj(d.variants, 'decisions.variants'), 'decisions.variants', obj, need, num, bad)
  if (d.pooled !== undefined) validateVariants(obj(d.pooled, 'decisions.pooled'), 'decisions.pooled', obj, need, num, bad)
  if (d.order_descriptive !== undefined) {
    const od = obj(d.order_descriptive, 'decisions.order_descriptive')
    for (const v of ['blis']) {
      if (od[v] === undefined) continue
      const fr = obj(od[v], `decisions.order_descriptive.${v}`)
      for (const f of Object.keys(fr)) {
        if (!(DECISION_FRONTS as readonly string[]).includes(f)) bad(`decisions.order_descriptive.${v}.${f}`, 'is not a front')
        const b = obj(fr[f], `decisions.order_descriptive.${v}.${f}`)
        need(b, ['mean', 'lo', 'hi', 'n_groups', 'n_cases', 'pairs', 'correct'], `decisions.order_descriptive.${v}.${f}`)
        for (const k of ['mean', 'lo', 'hi', 'n_groups', 'n_cases', 'pairs', 'correct']) num(b[k], `decisions.order_descriptive.${v}.${f}.${k}`)
      }
    }
  }
  if (d.pooled_descriptive !== undefined) {
    const pd = obj(d.pooled_descriptive, 'decisions.pooled_descriptive')
    for (const v of ['blis']) {
      if (pd[v] === undefined) continue
      const fr = obj(pd[v], `decisions.pooled_descriptive.${v}`)
      for (const f of Object.keys(fr)) {
        if (!(DECISION_FRONTS as readonly string[]).includes(f)) bad(`decisions.pooled_descriptive.${v}.${f}`, 'is not a front')
        const gr = obj(fr[f], `decisions.pooled_descriptive.${v}.${f}`)
        for (const g of Object.keys(gr)) {
          const path = `decisions.pooled_descriptive.${v}.${f}.${g}`
          if (g !== 'f1' && g !== 'distance') bad(path, 'is not a descriptive grade')
          const b = obj(gr[g], path)
          need(b, ['mean', 'lo', 'hi', 'n_groups', 'n_cases', 'undefined'], path)
          for (const k of ['mean', 'lo', 'hi', 'n_groups', 'n_cases', 'undefined']) num(b[k], `${path}.${k}`)
        }
      }
    }
  }
  if (d.cases !== undefined) {
    if (!Array.isArray(d.cases)) bad('decisions.cases', 'is not a list')
    ;(d.cases as unknown[]).forEach((raw, n) => {
      const path = `decisions.cases[${n}]`
      const c = obj(raw, path)
      need(c, ['key', 'model', 'chip', 'precision', 'isl', 'osl', 'points', 'fronts'], path)
      if (!Array.isArray(c.points) || c.points.length === 0) bad(`${path}.points`, 'is not a list of points')
      const fronts = obj(c.fronts, `${path}.fronts`)
      for (const f of DECISION_FRONTS) {
        const e = obj(fronts[f], `${path}.fronts.${f}`)
        for (const k of ['measured', 'blis']) {
          const list = e[k]
          if (!Array.isArray(list) || list.some((i) => !Number.isInteger(i) || i < 0 || i >= (c.points as unknown[]).length)) {
            bad(`${path}.fronts.${f}.${k}`, 'is not a list of positions of the case points')
          }
        }
      }
    })
  }
}

function validateVariants(
  variants: Record<string, unknown>,
  where: string,
  obj: (v: unknown, path: string) => Record<string, unknown>,
  need: (o: Record<string, unknown>, keys: string[], path: string) => void,
  num: (v: unknown, path: string, nullable?: boolean) => void,
  bad: (path: string, what: string) => never,
): void {
  for (const name of ['blis']) {
    if (variants[name] === undefined) continue   // a variant is written only when some case gave it
    const variant = obj(variants[name], `${where}.${name}`)
    for (const row of [...DECISION_FRONTS, 'mean']) {
      const r = obj(variant[row], `${where}.${name}.${row}`)
      for (const g of DECISION_GRADES) {
        const path = `${where}.${name}.${row}.${g}`
        const b = obj(r[g], path)
        need(b, ['mean', 'lo', 'hi', 'approximate', 'n_groups', 'n_cases', 'undefined'], path)
        for (const k of ['mean', 'lo', 'hi']) num(b[k], `${path}.${k}`, true)
        for (const k of ['n_groups', 'n_cases', 'undefined']) num(b[k], `${path}.${k}`)
        if (typeof b.approximate !== 'boolean') bad(`${path}.approximate`, 'is not true or false')
        if ('reason' in b && typeof b.reason !== 'string') bad(`${path}.reason`, 'is not a string')
      }
    }
  }
}

async function fetchJson(url: string, fetchImpl: typeof fetch): Promise<unknown> {
  let resp: Response
  try {
    resp = await fetchImpl(url, { cache: 'no-cache' })
  } catch (e) {
    throw new SummaryLoadError(`could not fetch ${url}: ${(e as Error).message}`)
  }
  if (!resp.ok) {
    throw new SummaryLoadError(`fetching ${url} returned HTTP ${resp.status}`)
  }
  try {
    return await resp.json()
  } catch (e) {
    throw new SummaryLoadError(`${url} is not valid JSON: ${(e as Error).message}`)
  }
}

export async function loadSummary(fetchImpl: typeof fetch = fetch, url = SUMMARY_URL): Promise<Summary> {
  return validateSummary(await fetchJson(url, fetchImpl))
}

/**
 * Load the run index. Returns null (not an error) when the site has no index yet — e.g. a repo
 * published before the picker existed, which still has data/latest/summary.json. The caller then
 * just shows the latest run with no picker.
 */
export async function loadIndex(fetchImpl: typeof fetch = fetch, url = INDEX_URL): Promise<RunIndex | null> {
  let raw: unknown
  try {
    raw = await fetchJson(url, fetchImpl)
  } catch {
    return null // no index published — degrade to latest-only, no picker
  }
  if (raw == null || typeof raw !== 'object' || !Array.isArray((raw as RunIndex).runs)) return null
  return raw as RunIndex
}

/** Load one run's summary by its data/-relative path (from a RunRef). */
export async function loadSummaryAt(path: string, fetchImpl: typeof fetch = fetch): Promise<Summary> {
  return validateSummary(await fetchJson(`data/${path}`, fetchImpl))
}

/**
 * Resolves a run selection (null = "latest", or a snapshot_id) to a summary, caching so each
 * distinct run is fetched once and always resolves to the SAME object. Two subtleties it exists to
 * get right:
 *   - The newest snapshot id and "latest" are the same bytes (CI keeps data/latest mirroring
 *     runs[0]), so they share one cache key. Entering/leaving the Compare view on the newest run —
 *     which toggles the hash between ?run=<newest> and no run — must not refetch or hand React a
 *     new-but-identical object, or the Overview headline flickers as its useMemos recompute.
 *   - A failed load is not cached, so a transient fetch error is retryable on the next navigation.
 * `want` must be in `index` unless it's null; an unknown id resolves to a loud "not in the index"
 * error (it may have aged out of retention).
 */
export class RunLoader {
  private readonly cache = new Map<string, Promise<Summary>>()
  constructor(
    private readonly index: RunIndex | null,
    private readonly loaders: { latest: () => Promise<Summary>; at: (path: string) => Promise<Summary> } = {
      latest: loadSummary,
      at: loadSummaryAt,
    },
  ) {}

  /** A stable cache key: null and the newest snapshot id both → 'latest'; unknown id → 'missing:<id>'. */
  keyFor(want: string | null): string {
    if (!want || (this.index && want === this.index.runs[0]?.snapshot_id)) return 'latest'
    return this.index && this.index.runs.some((r) => r.snapshot_id === want) ? want : `missing:${want}`
  }

  load(want: string | null): Promise<Summary> {
    const key = this.keyFor(want)
    const hit = this.cache.get(key)
    if (hit) return hit
    const p =
      key === 'latest'
        ? this.loaders.latest()
        : key.startsWith('missing:')
          ? Promise.reject(
              new SummaryLoadError(
                `run "${want}" is not in the published index (it may have aged out of the retention window)`,
              ),
            )
          : this.loaders.at(this.index!.runs.find((r) => r.snapshot_id === want)!.path)
    this.cache.set(key, p)
    p.catch(() => this.cache.delete(key)) // don't cache a rejection — let the next navigation retry
    return p
  }
}
