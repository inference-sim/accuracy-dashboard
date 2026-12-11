/**
 * The Overview (#242): overview.json's reader, the figures computed from it, their parity with the Details tab's own
 * aggregation of summary.json, and the page. The fixtures are built from the committed summary fixtures by
 * orchestrator/build_overview.py (test_build_overview.py checks they rebuild byte for byte).
 */
import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { aggregate, flattenPoints } from './aggregate'
import { validateSummary } from './load'
import {
  OverviewLoadError, OverviewNotPublished, TOO_FEW, configLabel, fetchOverview, figures, gapPercent, pointsOf, shouldFetchOverview,
  validateOverview, type OverviewDoc, type OvPoint,
} from './overview'
import { Scatter } from './components/OvCharts'
import { OverviewPage, earlyResultsReason } from './components/OverviewPage'
import { overviewFallback, parseRoute, routeToHash } from './route'
import type { Summary } from './types'

const read = (name: string) => JSON.parse(readFileSync(fileURLToPath(new URL(`../testdata/${name}`, import.meta.url)), 'utf8'))
const OV6 = (): OverviewDoc => validateOverview(read('render-fixture.v6.overview.json'))
const OVF = (): OverviewDoc => validateOverview(read('render-fixture.v5.fronts.overview.json'))
const S6 = (): Summary => validateSummary(read('render-fixture.v6.summary.json'))
const html = (doc: OverviewDoc | null, err: string | null = null) =>
  renderToStaticMarkup(<App summary={null} loadError={null} initialHash="#/" overview={doc} overviewError={err} />)

describe('routing: the Overview is the default, Details holds the tables', () => {
  it('opens the Overview with no hash and Details for an old link that names a table parameter', () => {
    expect(parseRoute('').view).toBe('overview')
    expect(parseRoute('#/').view).toBe('overview')
    for (const h of ['#/?sel=a|b|c|d', '#/?tier=all', '#/?grade=G1', '#/?run=x', '#/?mn=1', '#/?by=gpu', '#/?mode=estimate']) {
      expect(parseRoute(h).view).toBe('details')
    }
    expect(parseRoute('#/?view=classes').view).toBe('classes')
    expect(parseRoute('#/?view=dev').view).toBe('dev')
  })

  it('keeps the Overview when table parameters carry over from another tab', () => {
    for (const over of [{ grade: 'G2' as const }, { multinode: true }, { mode: 'estimate' as const }, { run: 'x' }, { by: 'chip', sv: 'h200' }]) {
      const hash = routeToHash({ ...parseRoute('#/'), ...over })
      expect(hash.startsWith('#/?view=overview&')).toBe(true)
      expect(parseRoute(hash).view).toBe('overview')
    }
    expect(routeToHash(parseRoute('#/'))).toBe('#/')            // with nothing else, the Overview stays a bare #/
  })

  it('round-trips the Details view', () => {
    const r = parseRoute('#/?view=details')
    expect(r.view).toBe('details')
    expect(routeToHash(r)).toBe('#/?view=details')
    expect(routeToHash(parseRoute('#/'))).toBe('#/')
  })

  it('fetches overview.json only on the Overview, once, and only in a browser', () => {
    expect(shouldFetchOverview('overview', null, null, true)).toBe(true)
    expect(shouldFetchOverview('details', null, null, true)).toBe(false)
    expect(shouldFetchOverview('overview', OV6(), null, true)).toBe(false)
    expect(shouldFetchOverview('overview', null, 'failed', true)).toBe(false)
    expect(shouldFetchOverview('overview', null, null, false)).toBe(false)
  })
})

describe('the reader', () => {
  it('accepts the fixtures and refuses another format, missing keys or a short row', () => {
    expect(OV6().points.length).toBe(9)
    const doc = read('render-fixture.v6.overview.json')
    expect(() => validateOverview({ ...doc, format: 'overview-0' })).toThrow(OverviewLoadError)
    const { role_keys: _, ...noKeys } = doc
    expect(() => validateOverview(noKeys)).toThrow(/role_keys/)
    const short = { ...doc, points: [doc.points[0].slice(1)] }
    expect(() => validateOverview(short)).toThrow(/wrong length/)
  })

  it('reports a missing or non-JSON file as not published, and an invalid one as an error', async () => {
    const answer = (status: number, body: string) => (async () => new Response(body, { status })) as unknown as typeof fetch
    await expect(fetchOverview(answer(404, ''))).rejects.toBeInstanceOf(OverviewNotPublished)
    await expect(fetchOverview(answer(200, '<html>'))).rejects.toBeInstanceOf(OverviewNotPublished)
    await expect(fetchOverview(answer(200, '{"format":"x"}'))).rejects.not.toBeInstanceOf(OverviewNotPublished)
  })
})

describe('parity with the Details tab', () => {
  it("gives the Details tab's MAPE and shape over the same points (aggregate.ts over summary.json)", () => {
    const pts = pointsOf(OV6())
    const want = aggregate(flattenPoints(S6()), 'all', 0)
    for (const m of ['ttft', 'tpot'] as const) {
      const got = figures(pts, m, 'run', 0)
      expect(got.mape).toBeCloseTo(want.mape[m] as number, 9)
      if (typeof want.shape[m] === 'number') expect(got.shape).toBeCloseTo(want.shape[m] as number, 9)
      expect(got.n).toBe(want.mape.n)
    }
  })

  it('withholds a figure under the role-key minimum, as the Details tab does', () => {
    const pts = pointsOf(OV6())
    const keys = figures(pts, 'tpot', 'run', 0).roleKeys
    expect(figures(pts, 'tpot', 'run', keys).mape).not.toBe(TOO_FEW)
    expect(figures(pts, 'tpot', 'run', keys + 1).mape).toBe(TOO_FEW)
  })

  it('counts a folded repeat by its runs in the headline and by its row elsewhere', () => {
    const doc = OV6()
    const row = 0
    const shown = doc.points[row]![15] as number          // error_ttft_pct of the row
    doc.repeat_runs = [[row, 'run-a', null, 1, 1, shown + 10, 0], [row, 'run-b', null, 1, 1, shown - 10, 0]]
    const pts = pointsOf(doc)
    expect(figures(pts, 'ttft', 'run', 0).n).toBe(9)
    expect(figures(pts, 'ttft', 'run', 0, true).n).toBe(10)
  })
})

describe('the role-key minimum (COV-13)', () => {
  it('gates the shape on the role keys of the points that have one, not of those that have an error', () => {
    const doc = OV6()
    const pts = pointsOf(doc)
    const keys = figures(pts, 'tpot', 'run', 0).roleKeys
    // keep the shape on one deployment's points only: the error still rests on every deployment, the shape on one
    const one = pts[0]!.roleKey
    for (const p of pts) if (p.roleKey !== one) p.run.shape.tpot = null
    const f = figures(pts, 'tpot', 'run', keys)
    expect(f.mape).not.toBe(TOO_FEW)
    expect(f.shape).toBe(TOO_FEW)
  })

  it('names in a note only a group of at least the minimum of deployments', () => {
    const doc = OV6()
    const pts = pointsOf(doc)
    const names = (p: OvPoint) => `group-${p.model}-${p.gpu}-${p.workload}`
    const keysOf = (g: OvPoint[]) => new Set(g.map((p) => p.roleKey)).size
    const most = Math.max(...[...new Map(pts.map((p) => [names(p), pts.filter((q) => names(q) === names(p))])).values()].map(keysOf))
    const notes = (min: number) => renderToStaticMarkup(<Scatter points={pts} metric="tpot" mode="run" names={names} minRoleKeys={min} />)
    const noted = (min: number) => (notes(min).match(/<g class="ov-anno">/g) ?? []).length
    expect(noted(most)).toBeGreaterThan(0)
    expect(noted(most + 1)).toBe(0)                           // no group clears the minimum: no note
  })
})

describe('the page', () => {
  it('opens on the two questions with their figures, the evidence and the provenance', () => {
    const h = html(OVF())
    expect(h).toContain('How accurately BLIS simulates LLM inference serving')
    for (const s of ['Latency fidelity', 'Configuration selection', 'Predicted vs. measured', 'Error by group', 'Where these numbers come from']) {
      expect(h).toContain(s)
    }
    expect(h).toContain('ε-dominance agreement')
    expect(h).toContain('Pareto-set F1')
    expect(h).toContain('How to read this section')
    expect(h).toContain('Configurations on the Pareto front, measured vs. BLIS')
    expect(h).not.toMatch(/\bXIT?\b(?![^<]*<\/code>)/)                   // no front codes on the Overview
  })

  it('renders the filters as the styled dropdown, never a native <select> (same convention as the slice picker)', () => {
    const h = html(OVF())
    expect(h).not.toContain('<select')                                   // native selects were replaced (jgchn review)
    expect(h).toContain('dd-trigger')                                    // the styled Dropdown's trigger
    for (const label of ['aria-label="Model"', 'aria-label="GPU"', 'aria-label="Decision case"']) {
      expect(h).toContain(label)                                         // each filter kept its accessible name
    }
  })

  it('keeps the release, the data source and the run out of the header and under "Where these numbers come from"', () => {
    const doc = OVF()
    doc.run = { url: 'https://github.com/inference-sim/accuracy-dashboard/actions/runs/42' }
    const h = html(doc)
    const header = h.slice(h.indexOf('<header'), h.indexOf('</header>'))
    for (const s of ['InferenceX', 'v0.', 'measurements through']) expect(header).not.toContain(s)
    const prov = h.slice(h.indexOf('Where these numbers come from'))
    expect(prov).toContain('actions/runs/42')
    expect(html(OVF())).toContain('actions/workflows/api-nightly.yml')     // without a run: the nightly workflow
  })

  it('says why the configuration-selection figures are early results', () => {
    const doc = OVF()
    const h = html(doc)
    expect(h).toMatch(/aria-label="Why early results"[^>]*>[^]*?Early results/)     // the badge is a tooltip trigger
    const why = earlyResultsReason(doc)
    expect(why).toContain(`rest on ${doc.decisions!.counts.groups} model–GPU groups, below the ${doc.decisions!.min_groups}`)
  })

  it('reads "too few" where a figure rests on fewer role keys than the minimum', () => {
    expect(html(OV6())).toContain('too few')
  })

  it('says so, with a link to Details, when overview.json is not published', () => {
    const h = html(null, 'data/latest/overview.json answered 404')
    expect(h).toContain('Could not load the Overview')
    expect(h).toContain('#/?view=details')
  })

  it('opens Details with a notice, not an empty Overview, when overview.json is not published (#252)', () => {
    const h = renderToStaticMarkup(
      <App summary={S6()} loadError={null} initialHash="#/" overviewError="data/latest/overview.json answered 404" overviewNotPublished />,
    )
    expect(h).toContain('class="ov-fallback"')
    expect(h).toContain('The Overview is not published for this site yet; it appears after the next nightly run.')
    expect(h).toMatch(/class="tab on"[^>]*>Details</)
    expect(h).toContain('table class="readout')
    expect(h).not.toContain('class="ov-missing"')
  })

  it('moves only a visit that opened on the Overview and is still there to Details, keeping its parameters', () => {
    const ov = parseRoute('#/?view=overview&mode=estimate')
    expect(overviewFallback('overview', ov)).toEqual({ ...ov, view: 'details' })
    expect(overviewFallback('overview', parseRoute('#/'))?.view).toBe('details')
    // A click on the Overview tab from another tab stays on the Overview, which explains itself.
    expect(overviewFallback('classes', parseRoute('#/'))).toBeNull()
    expect(overviewFallback('details', parseRoute('#/'))).toBeNull()
    // A reader who left the Overview before the fetch failed is not moved.
    expect(overviewFallback('overview', parseRoute('#/?view=classes'))).toBeNull()
  })

  it('shows no fallback notice on Details when overview.json is published', () => {
    const h = renderToStaticMarkup(<App summary={S6()} loadError={null} initialHash="#/?view=details" overview={OV6()} />)
    expect(h).not.toContain('ov-fallback')
  })

  it('explains a missing overview.json on the Overview tab in one sentence, and ends an error with one full stop', () => {
    const missing = renderToStaticMarkup(<OverviewPage doc={null} error="data/latest/overview.json answered 404" notPublished />)
    expect(missing).toContain('It appears after the next nightly run. The full results are on the')
    expect(missing).not.toContain('answered 404')
    const broken = renderToStaticMarkup(<OverviewPage doc={null} error="bad format" notPublished={false} />)
    expect(broken).toContain('bad format. The full results')
    const dotted = renderToStaticMarkup(<OverviewPage doc={null} error="bad format." notPublished={false} />)
    expect(dotted).toContain('bad format. The full results')
  })

  it('has the five tabs, Overview first', () => {
    const h = html(OV6())
    const tabs = [...h.matchAll(/class="tab(?: on)?"[^>]*>([^<]+)</g)].map((m) => m[1])
    expect(tabs).toEqual(['Overview', 'Classes', 'Sources', 'Details', 'For developers'])
  })
})

describe('labels', () => {
  it('reads a configuration and a front distance plainly', () => {
    expect(configLabel('vllm|tp8ep8dpa|mtp')).toBe('TP8 · EP8 · DP attention · MTP')
    expect(configLabel('vllm|tp4')).toBe('TP4')
    expect(gapPercent(Math.log(1.1))).toBeCloseTo(10, 9)
    expect(gapPercent(-0.2)).toBe(0)
  })
})

describe('throughput per GPU (#251)', () => {
  const OV7 = (): OverviewDoc => validateOverview(read('render-fixture.v7.overview.json'))
  /** The same file in overview-1's form, as the nightly published it before #251: throughput's columns taken out. */
  const asV1 = (doc: OverviewDoc): unknown => {
    const keep = doc.columns.map((c, i) => [c, i] as const).filter(([c]) => !/tput/.test(c)).map(([, i]) => i)
    const keepR = doc.run_columns.map((c, i) => [c, i] as const).filter(([c]) => !/tput/.test(c)).map(([, i]) => i)
    return {
      ...doc, format: 'overview-1',
      columns: keep.map((i) => doc.columns[i]), points: doc.points.map((r) => keep.map((i) => r[i])),
      run_columns: keepR.map((i) => doc.run_columns[i]), repeat_runs: doc.repeat_runs.map((r) => keepR.map((i) => r[i])),
    }
  }

  it('reads an overview-1 file, published before throughput, with TTFT and TPOT unchanged and throughput absent', () => {
    const v2 = OV7()
    const v1 = validateOverview(asV1(v2))
    const a = pointsOf(v1), b = pointsOf(v2)
    expect(a.map((p) => p.run.err.tpot)).toEqual(b.map((p) => p.run.err.tpot))
    expect(a.map((p) => p.run.err.ttft)).toEqual(b.map((p) => p.run.err.ttft))
    expect(a.every((p) => p.run.err.tput == null && p.measured.tput == null)).toBe(true)
    expect(() => validateOverview({ ...(asV1(v2) as object), format: 'overview-2' })).toThrow(/columns/)
    expect(() => validateOverview({ ...(v2 as object), format: 'overview-3' })).toThrow(/format/)
  })

  it('carries each point\'s throughput, and computes its figures as the latencies\' are', () => {
    const pts = pointsOf(OV7())
    const t = pts.filter((p) => p.run.err.tput != null)
    // the contract fixture's TP4 curve: errors +10%, +5%, +10%; shapes -4.5455% and 0 after the anchor
    expect(t.map((p) => p.run.err.tput).sort()).toEqual([10, 10, 5].sort())
    const f = figures(pts, 'tput', 'run', 0)
    expect(f.n).toBe(3)
    expect(f.mape).toBeCloseTo(25 / 3, 9)
    expect(f.shape).toBeCloseTo(4.5455 / 2, 4)
    expect(f.within20).toBe(100)
    expect(figures(pts, 'tput', 'run', 10).mape).toBe(TOO_FEW)       // one deployment, under the role-key minimum
  })

  it('shows throughput beside TTFT and TPOT only when the data has it', () => {
    const with7 = html(OV7())
    expect(with7).toContain('Performance fidelity')
    expect(with7).toContain('Throughput/GPU')
    expect(with7).not.toMatch(/NaN|undefined/)
    for (const h of [html(OV6()), html(validateOverview(asV1(OV7())))]) {
      expect(h).toContain('Latency fidelity')
      expect(h).not.toContain('Performance fidelity')
      expect(h).not.toContain('Throughput/GPU')
    }
  })

  /** The v7 fixture with a blis estimate of throughput on the TP4 curve, and its c=2 row folded from two runs. */
  const withEstimateAndRuns = (): OverviewDoc => {
    const d = OV7()
    const c = (k: string) => d.columns.indexOf(k)
    const r = (k: string) => d.run_columns.indexOf(k)
    const rows = d.points.map((row, i) => [row, i] as const).filter(([row]) => row[c('error_tput_pct')] != null)
    const est = [12, -6, 3]
    rows.forEach(([row], i) => {
      row[c('estimate_tput_per_gpu')] = 1000
      row[c('estimate_error_tput_pct')] = est[i]!
      row[c('estimate_shape_tput')] = i === 0 ? null : est[i]! / 2
    })
    const [, folded] = rows[1]!
    const run = (id: string, errTput: number) => {
      const out: (number | string | boolean | null)[] = d.run_columns.map(() => null)
      out[r('row')] = folded
      out[r('point_id')] = id
      out[r('role_key')] = d.points[folded]![c('role_key')] ?? null
      out[r('error_ttft_pct')] = d.points[folded]![c('error_ttft_pct')] ?? null
      out[r('error_tpot_pct')] = d.points[folded]![c('error_tpot_pct')] ?? null
      out[r('measured_tput_per_gpu')] = 1800
      out[r('error_tput_pct')] = errTput
      return out
    }
    return validateOverview({ ...d, repeat_runs: [...d.repeat_runs, run('r1', 5), run('r2', -15)] })
  }

  it('computes the fast estimate\'s throughput figures from its own columns', () => {
    const f = figures(pointsOf(withEstimateAndRuns()), 'tput', 'estimate', 0)
    expect(f.n).toBe(3)
    expect(f.mape).toBeCloseTo((12 + 6 + 3) / 3, 9)
    expect(f.shape).toBeCloseTo((3 + 1.5) / 2, 9)
    expect(f.within20).toBe(100)
  })

  it('counts a folded row\'s runs, each with its own throughput error, in the headline over runs', () => {
    const pts = pointsOf(withEstimateAndRuns())
    // rows: +10 (c1) and +10 (c4); the folded c2 row is replaced by its runs, +5 and -15
    const byRun = figures(pts, 'tput', 'run', 0, true)
    expect(byRun.n).toBe(4)
    expect(byRun.mape).toBeCloseTo((10 + 10 + 5 + 15) / 4, 9)
    expect(byRun.within20).toBe(100)
    const byRow = figures(pts, 'tput', 'run', 0)
    expect(byRow.n).toBe(3)                                            // the tables count rows, as the summary's tree does
  })

  it('draws a throughput scatter in tokens per second per GPU', () => {
    const pts = pointsOf(OV7())
    const svg = renderToStaticMarkup(<Scatter points={pts} metric="tput" mode="run" names={() => 'x'} minRoleKeys={0} />)
    expect(svg).toContain('throughput per GPU, tok/s/GPU')
    expect(svg).toMatch(/tok\/s\/GPU · BLIS/)
    expect(svg).not.toMatch(/\d ms\b/)
  })
})
