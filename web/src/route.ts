/**
 * The deep-link scheme, mirroring inference-sim/leaderboard/web/src/route.ts: a hash-carried
 * query so the back button works and a selected row can be linked, screenshotted, or shared
 * (RFC B3: deep-link, row-select → points table, default view). Reader and writer live in one
 * module so they cannot drift.
 *
 *   #/?run=<snapshot_id>&runB=<snapshot_id>&sel=<sweepKey>&grade=<G1|G2|G3|all>&mn=<0|1>&by=<attribute>&sv=<slice>&mode=<run|estimate>
 *
 * `run` selects which published nightly snapshot to view (absent = the latest). Choosing a run
 * only loads older results — it never triggers a new evaluation.
 * `mode` picks which figure the tables show for each point: `run` (the default; a full `blis
 * replay`) or `estimate` (a `blis estimate` figure for the same point, where one was computed —
 * see aggregate.ts FigureMode). Not "estimated": that word already names a fidelity grade below
 * G1 (isEstimated in types.ts) and means something else entirely.
 * `runB` (optional) is the SECOND run for the A-vs-B compare view (RFC discussion #2 point 3):
 * when present, the page shows the per-metric Δ over the points BOTH runs scored, instead of the
 * single-run Overview. Absent = single-run mode (the default; the Overview is untouched).
 * `sel` is the selected topology's sweepKey (model|workload|gpu|topoLabel). Absent = default
 * view (nothing selected). grade is a cumulative filter on the closeness grade: G1, G2 (G1 and G2),
 * G3 (G1 to G3) or all (every graded point, the default). An old link's `tier=` is read as a
 * grade: measured_or_resolved is G1, anything else is all; main.tsx rewrites such a link to
 * `grade=` so it keeps working.
 * mn (multi-node) defaults to 0 (hidden).
 * `by` names the attribute to slice by (COV-13) and `sv` the slice drilled into; `sv` without a
 * known `by` is ignored.
 *
 * An old link's `vllm=` parameter (a version filter that no longer exists) is ignored.
 */

import { sliceAttr } from './slice'

/** The cumulative grade filter: a point is shown when its grade is at or above the named one. */
export type GradeFilter = 'G1' | 'G2' | 'G3' | 'all'
export const GRADE_FILTERS: GradeFilter[] = ['G1', 'G2', 'G3', 'all']

/** Which figure the tables show for each point (aggregate.ts's flattenPoints reads this). */
export type FigureMode = 'run' | 'estimate'
export const FIGURE_MODES: FigureMode[] = ['run', 'estimate']

export type View = 'overview' | 'details' | 'classes' | 'sources' | 'dev'
export const VIEWS: View[] = ['overview', 'classes', 'sources', 'details', 'dev']

/** Parameters only the tables use. A link that names one but no view is a link to the tables from before the Overview
 *  (#242), so it opens Details: old shared links keep working. */
const TABLE_PARAMS = ['sel', 'grade', 'tier', 'run', 'mn', 'by', 'sv', 'mode']

export interface RouteState {
  /** Which page: "overview" (the latest run's accuracy at a glance, read from overview.json, #242), "details" (the full tables
   *  of one run, read from summary.json), "classes", "sources", or "dev" (BLIS developers: pick and compare runs, #23). */
  view: View
  /** snapshot_id of the run being viewed, or null for the latest. */
  run: string | null
  /** snapshot_id of the second run to compare against (A-vs-B); null = single-run mode. */
  runB: string | null
  sel: string | null
  /** The closeness grades shown, cumulatively. */
  grade: GradeFilter
  multinode: boolean
  /** The attribute the accuracy is sliced by (slice.ts), and the slice drilled into, or null. */
  by: string | null
  sv: string | null
  /** Which figure the tables show: a full `blis replay` (the default) or a `blis estimate`. */
  mode: FigureMode
}

export const DEFAULT_ROUTE: RouteState = {
  view: 'overview',
  run: null,
  runB: null,
  sel: null,
  grade: 'all',
  multinode: false,
  by: null,
  sv: null,
  mode: 'run',
}

function query(hash: string): URLSearchParams {
  const q = hash.indexOf('?')
  return new URLSearchParams(q < 0 ? '' : hash.slice(q + 1))
}

export function parseRoute(hash: string): RouteState {
  const p = query(hash)
  const g = p.get('grade')
  const legacy = p.get('tier')
  const grade: GradeFilter =
    g === 'G1' || g === 'G2' || g === 'G3' ? g : g === null && legacy === 'measured_or_resolved' ? 'G1' : 'all'
  const sel = p.get('sel')
  const run = p.get('run')
  const runB = p.get('runB')
  // A link from before the developer tab existed that names a second run still opens the
  // comparison, and a link from before the Overview that names a table parameter opens Details,
  // so old shared links keep working.
  const v = p.get('view')
  const view: View =
    v === 'dev' || (runB && runB !== '')
      ? 'dev'
      : v === 'classes' || v === 'sources' || v === 'details' || v === 'overview'
        ? v
        : TABLE_PARAMS.some((k) => p.has(k))
          ? 'details'
          : 'overview'
  const by = sliceAttr(p.get('by'))?.id ?? null
  const sv = p.get('sv')
  const mode: FigureMode = p.get('mode') === 'estimate' ? 'estimate' : 'run'
  return {
    view,
    run: run && run !== '' ? run : null,
    runB: runB && runB !== '' ? runB : null,
    sel: sel && sel !== '' ? sel : null,
    grade,
    multinode: p.get('mn') === '1',
    by,
    sv: by && sv ? sv : null,
    mode,
  }
}

export function routeToHash(state: RouteState): string {
  const p = new URLSearchParams()
  if (state.view === 'dev') p.set('view', 'dev')
  if (state.view === 'classes') p.set('view', 'classes')
  if (state.view === 'sources') p.set('view', 'sources')
  if (state.view === 'details') p.set('view', 'details')
  if (state.run) p.set('run', state.run)
  if (state.runB) p.set('runB', state.runB)
  if (state.sel) p.set('sel', state.sel)
  if (state.grade !== DEFAULT_ROUTE.grade) p.set('grade', state.grade)
  if (state.multinode) p.set('mn', '1')
  if (state.by) p.set('by', state.by)
  if (state.by && state.sv) p.set('sv', state.sv)
  if (state.mode !== DEFAULT_ROUTE.mode) p.set('mode', state.mode)
  // Only a bare `#/` means the Overview by default: with any other parameter (a table filter kept across a tab switch) the view
  // is named, so parseRoute does not read it as a pre-Overview tables link and open Details.
  if (state.view === 'overview' && p.toString()) {
    const rest = p.toString()
    return `#/?view=overview&${rest}`
  }
  const qs = p.toString()
  return qs ? `#/?${qs}` : '#/'
}

/**
 * Where a visit goes when overview.json is not published (#252): a visit that opened on the Overview and is still there moves to
 * Details, keeping its other parameters; any other case (a click on the Overview tab from another tab, or a reader who has
 * already moved on) stays put, and null says so.
 */
export function overviewFallback(startView: View, current: RouteState): RouteState | null {
  return startView === 'overview' && current.view === 'overview' ? { ...current, view: 'details' } : null
}
