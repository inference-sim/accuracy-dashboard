/**
 * v3 snapshots (design §11.3, COV-11): the headline over every graded point, G1 to G4, with each
 * grade's share, count and accuracy, "too few points" for a figure under the minimum, and the
 * points marked by grade. The fixtures are built by orchestrator/build_summary_v2.py from the
 * contract fixture (run-a; run-b with one point that timed out). v1 and v2 keep their own tests.
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { validateSummary } from './load'
import { aggregatePair, flattenPoints, intersectByKey } from './aggregate'
import { formatFigure } from './format'
import { sortModelKeys } from './sort'
import { buildRows } from './tree'
import { ProvenanceBody } from './components/Provenance'
import { Compare } from './components/Compare'
import { Headline } from './components/Headline'
import { isEstimated, type GroundTruthSource, type Summary } from './types'

const load = (name: string): Summary =>
  validateSummary(JSON.parse(readFileSync(fileURLToPath(new URL(`../testdata/${name}`, import.meta.url)), 'utf8')))
const v3a = () => load('render-fixture.v3.summary.json')
const v3b = () => load('render-fixture.v3b.summary.json')

function render(el: React.ReactElement): { html: string; errors: string[] } {
  const errors: string[] = []
  const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
    errors.push(a.map(String).join(' '))
  })
  const html = renderToStaticMarkup(el)
  spy.mockRestore()
  return { html, errors }
}

const headline = (h: string) => h.match(/<section class="headline"[\s\S]*?<\/section>/)![0]

describe('a v3 snapshot renders', () => {
  it('with zero console errors and no NaN, undefined or null', () => {
    const { html, errors } = render(<App summary={v3a()} loadError={null} initialHash="#/?tier=all" />)
    expect(errors.join('\n')).toBe('')
    for (const bad of ['NaN', 'undefined', '>null<']) expect(html).not.toContain(bad)
  })

  it('heads the page with the accuracy over G1 to G4, and says "too few points" under the minimum', () => {
    const h = headline(render(<App summary={v3a()} loadError={null} initialHash="#/?view=details" />).html)
    expect(h).toContain('G1 to G4')
    // run-a holds 9 graded points, under the minimum of 10: no figure is shown as a number.
    expect(h).toContain('too few points')
    expect(h).not.toMatch(/\d+\.\d%<\/div><div class="stat-label">Mean time/)
    expect(h).toContain('9 graded of 14 measurements, 5 not scored')
  })

  it('shows every graded grade with its count, share and accuracy', () => {
    const h = headline(render(<App summary={v3a()} loadError={null} initialHash="#/?view=details" />).html)
    for (const g of ['G1', 'G2', 'G3', 'G4']) expect(h).toContain(`<th scope="row">${g} `)
    // Under the minimum a grade shows its count and no share (COV-11): G1, G2 and G4 hold 3 points, G3 none.
    expect(h).toContain('<td class="num">3</td><td class="num toofew">too few points</td>')
    expect(h).toContain('<td class="num">0</td><td class="num toofew">too few points</td>')
    expect(h).not.toContain('33.3%')
  })

  it('shows a figure over enough points as a number with its count', () => {
    const s = v3a()
    const h = s.headline!
    const big = { ...h, headline: { ttft: { mape: 12.34, n: 40 }, tpot: { mape: 5.5, n: 40 } } }
    const html = renderToStaticMarkup(
      <Headline totals={s.totals} tier="all" points={9} models={3} blisRelease="v0.12.0" dataDate={null} graded={big} />,
    )
    expect(html).toContain('12.3%')
    expect(html).toContain('40 points')
  })

  it('names the grade and each substitution in a point\'s tooltip', () => {
    const pts = flattenPoints(v3a())
    // The scorer grades no point G1 until the four conditions it does not check are graded
    // (grade.UNCHECKED_KINDS), so the fixture holds none; a G1 record is a G2 one with nothing named.
    expect(pts.some((p) => p.fidelity?.grade === 'G1')).toBe(false)
    const g2 = pts.find((p) => p.fidelity?.grade === 'G2')!
    const g1 = { fidelity: { ...g2.fidelity!, grade: 'G1' as const, substitutions: [] } }
    const g4 = pts.find((p) => p.fidelity?.grade === 'G4' && p.fidelity.run_release === '0.25.0')!
    expect(renderToStaticMarkup(<ProvenanceBody fidelity={g1.fidelity!} />)).toContain('G1 · Exact match')
    const four = renderToStaticMarkup(<ProvenanceBody fidelity={g4.fidelity!} />)
    expect(four).toContain('G4')
    expect(four).toContain('measured on vLLM 0.25.0')
  })

  it('puts only G1 points in the exact tier', () => {
    const pts = flattenPoints(v3a())
    for (const p of pts) {
      expect(isEstimated(p.fidelity)).toBe(p.fidelity!.grade !== 'G1')
      expect(p.tier).toBe(p.fidelity!.grade === 'G1' ? 'measured_or_resolved' : 'all')
    }
    expect(isEstimated({ ...pts[0]!.fidelity!, grade: 'G1', substitutions: [] })).toBe(false)
  })

  it('counts graded points over every point, and a failed one apart', () => {
    const a = render(<App summary={v3a()} loadError={null} initialHash="#/?view=details" />).html
    expect(a).toMatch(/points graded<\/span><\/span> <b>9<\/b> of 14|points graded.*?<b>9<\/b> of 14/)
    const b = render(<App summary={v3b()} loadError={null} initialHash="#/?view=details" />).html
    expect(b).toMatch(/failed <b>1<\/b>/)
  })
})


describe('a v3 node over fewer than the minimum points (COV-11)', () => {
  it('shows "too few points" in the table at every level, never a number', () => {
    const s = v3a()
    const html = render(<App summary={s} loadError={null} initialHash="#/?tier=all" />).html
    const table = html.slice(html.indexOf('<table class="readout"'), html.indexOf('</table>', html.indexOf('<table class="readout"')))
    expect(table).toContain('<span class="num">too few points</span>')
    expect(table).not.toMatch(/<span class="num">\d/)
  })

  it('aggregates a count under the minimum as too few points, and sorts it as missing', () => {
    const pts = flattenPoints(v3a()).slice(0, 3)
    const under = aggregatePair(pts, 10)
    expect(under.all.mape.ttft).toBe('too few points')
    expect(under.all.mape.n).toBe(3)
    expect(aggregatePair(pts).all.mape.ttft).toEqual(expect.any(Number))
    const rows = buildRows(pts, new Set(), 10)
    expect(sortModelKeys(rows, { key: 'ttft_mape', dir: 1 }, 'all')).toEqual(rows.map((r) => r.label))
    const num = { ...rows[0]!, label: 'zz', metrics: aggregatePair(pts, 0) }
    expect(sortModelKeys([rows[0]!, num], { key: 'ttft_mape', dir: 1 }, 'all')).toEqual(['zz', rows[0]!.label])
  })

  it('formats such a figure as the text, not a percent', () => {
    expect(formatFigure('too few points')).toBe('too few points')
    expect(formatFigure(12.34)).toBe('12.3%')
    expect(formatFigure(null)).toBe('—')
  })
})

describe('Compare across v3 runs applies the minimum point count to the overall change', () => {
  const overall = (a: Summary, b: Summary) =>
    render(<Compare a={a} b={b} tier="all" />).html.match(/<div class="cmp-overall-grid">[\s\S]*?<\/div><\/div>/)![0]

  it('says "too few points" where the shared points are fewer than the minimum', () => {
    const a = v3a()
    const b = v3b()
    // run-a holds 9 graded points and run-b 8 of them: both under the minimum of 10.
    expect(a.min_points).toBe(10)
    const { pairs } = intersectByKey(flattenPoints(a), flattenPoints(b))
    expect(pairs.length).toBeLessThan(10)
    const h = overall(a, b)
    expect(h).toContain('too few points')
    expect(h).not.toMatch(/[+−-]\d+\.\d/)
  })

  it('shows numbers when neither run states a minimum above the points it has', () => {
    const a = v3a()
    const b = v3b()
    a.min_points = b.min_points = 1
    const h = overall(a, b)
    expect(h).not.toContain('too few points')
    expect(h).toMatch(/[+−-]\d+\.\d/)
  })

  it('uses the larger of the two minimums', () => {
    const a = v3a()
    const b = v3b()
    a.min_points = 1
    b.min_points = 10
    expect(overall(a, b)).toContain('too few points')
  })
})

// ------------------------------------------------ ground_truth.sources: a date range and pull date per source
const DUMP: GroundTruthSource = {
  id: 'dump', name: 'SemiAnalysis InferenceX database dump', ref: 'db-dump/2026-10-01', ref_sha256: 'd'.repeat(64),
  cutoff: '2026-10-01', measurement_date_from: '2026-09-03', measurement_date_through: '2026-09-30',
  pulled_at: '2026-10-02T08:00:00Z',
}
const API: GroundTruthSource = {
  id: 'api', name: 'SemiAnalysis InferenceX API', ref: 'api-2026-10-23', ref_sha256: '2'.repeat(64),
  measurement_date_from: '2026-10-02', measurement_date_through: '2026-10-21', pulled_at: '2026-10-23T00:00:00Z',
}
const withSources = (sources: GroundTruthSource[]): Summary => {
  const s = v3a()
  s.provenance!.ground_truth.sources = sources
  return s
}
const about = (s: Summary) => {
  const html = render(<App summary={s} loadError={null} initialHash="#/?view=details" />).html
  return html.slice(html.indexOf('class="about-prov"'))
}

describe('ground-truth sources show their own dates', () => {
  it('lists the dump and the API feed, each with its range and pull date, and the dump cutoff', () => {
    const html = about(withSources([DUMP, API]))
    const dump = html.slice(html.indexOf('data-source="dump"'), html.indexOf('data-source="api"'))
    const api = html.slice(html.indexOf('data-source="api"'))
    expect(dump).toContain('>2026-10-01<')
    expect(dump).toContain('before 2026-10-01')
    expect(dump).toContain('2026-09-03 to 2026-09-30')
    expect(dump).toContain('2026-10-02 08:00 UTC')
    expect(api).toContain('2026-10-02 to 2026-10-21')
    expect(api).toContain('2026-10-23 00:00 UTC')
    expect(api).not.toContain('cutoff')
  })

  it('names the dump and the API feed in the headline, each with its own range', () => {
    const h = render(<App summary={withSources([DUMP, API])} loadError={null} initialHash="#/?view=details" />).html.match(
      /<p class="context">[\s\S]*?<\/p>/)![0]
    expect(h).toContain('InferenceX dump 2026-10-01 data range 2026-09-03 to 2026-09-30, pulled 2026-10-02')
    expect(h).toContain('InferenceX API feed data range 2026-10-02 to 2026-10-21, API pull date 2026-10-23')
  })

  it('shows no dump and no dump date when the summary has no dump entry', () => {
    const html = about(withSources([API]))
    expect(html).not.toContain('data-source="dump"')
    expect(html).not.toContain('cutoff')
    expect(html).toContain('2026-10-23 00:00 UTC')
    // The committed shape, with no sources at all, still renders the one pull date and range.
    const bare = v3a()
    delete bare.provenance!.ground_truth.sources
    const old = about(bare)
    expect(old).not.toContain('data-source=')
    expect(old).toContain('>API pull date<')
    expect(old).toContain('>data range<')
  })

  it('shows a dash, not a date, for a source with no measurement dates', () => {
    const html = about(withSources([{ ...API, measurement_date_from: null, measurement_date_through: null }]))
    expect(html).toMatch(/data range<\/span><span class="v">—<\/span>/)
  })

  it('refuses a malformed sources list instead of failing in the rail', () => {
    const raw = JSON.parse(readFileSync(fileURLToPath(new URL('../testdata/render-fixture.v3.summary.json', import.meta.url)), 'utf8'))
    raw.provenance.ground_truth.sources = [{ id: 'dump' }]
    expect(() => validateSummary(raw)).toThrow(/sources\[0\]\.ref/)
    raw.provenance.ground_truth.sources = 'dump'
    expect(() => validateSummary(raw)).toThrow(/sources/)
  })
})

describe('a v7 snapshot (throughput per GPU beside TTFT and TPOT, #251) loads and renders', () => {
  const v7 = () => load('render-fixture.v7.summary.json')
  it('validates, and carries throughput on its points', () => {
    const s = v7()
    expect(s.schema_version).toBe(7)
    const raw = JSON.parse(readFileSync(fileURLToPath(new URL('../testdata/render-fixture.v7.summary.json', import.meta.url)), 'utf8'))
    expect(raw.metrics).toEqual(['ttft', 'tpot', 'tput'])
    expect(raw.headline.headline.tput).toBeDefined()
  })
  it('renders Details with zero console errors and no NaN or undefined', () => {
    const { html, errors } = render(<App summary={v7()} loadError={null} initialHash="#/?view=details" />)
    expect(errors).toEqual([])
    expect(html).not.toMatch(/NaN|undefined/)
    expect(html).toContain('table class="readout')
  })
  it('recomputes the same TTFT and TPOT aggregates as the v6 snapshot of the same contract points, and adds throughput', () => {
    const a = aggregatePair(flattenPoints(v7()))
    const b = aggregatePair(flattenPoints(load('render-fixture.v6.summary.json')))
    const latency = (x: typeof a) => JSON.parse(JSON.stringify(x, (k, v) => (k === 'tput' ? undefined : v)))
    // n and roleKeys are the larger over the block's metrics: throughput is on fewer points, so they are unchanged
    expect(latency(a)).toEqual(latency(b))
    expect(b.all.mape.tput).toBeUndefined()
    // the TP4 curve's three throughput errors, +10%, +5%, +10%, and its two shapes after the anchor, -4.5455% and 0
    expect(a.all.mape.tput).toBeCloseTo(25 / 3, 9)
    expect(a.all.shape.tput).toBeCloseTo(4.5455 / 2, 4)
  })
})

describe('throughput per GPU on the Details tab (summary v7, #251)', () => {
  const v7 = () => load('render-fixture.v7.summary.json')
  const v6 = () => load('render-fixture.v6.summary.json')
  const TP4 = 'deepseek-v4.1-flash|agentx|h200|dp1 · ep1 · pp1 · tp4 · fp4 · mtp'
  const details = (s: Summary, sel?: string) =>
    render(<App summary={s} loadError={null} initialHash={`#/?view=details${sel ? `&sel=${encodeURIComponent(sel)}` : ''}`} />)

  it('shows throughput in the headline, the grade table and the summary tree when the summary has it, with no error', () => {
    const { html, errors } = details(v7())
    expect(errors).toEqual([])
    expect(html).not.toMatch(/NaN|undefined/)
    expect(headline(html)).toContain('Throughput per GPU, G1 to G4')
    expect(html).toContain('Throughput error')                   // the grade table's column
    expect(html).toMatch(/<th class="sep" colSpan="2">Throughput per GPU<\/th>|<th class="sep" colspan="2">Throughput per GPU<\/th>/)
  })

  it('lists each point\'s measured and predicted throughput and its error in the points table', () => {
    const { html } = details(v7(), TP4)
    expect(html).toContain('(tok/s/GPU)')
    const row = (c: number) => html.match(new RegExp(`<tr[^>]*><td class="mono">${c}</td>[\\s\\S]*?</tr>`))![0]
    const cells = (r: string) => [...r.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => m[1]!.replace(/<[^>]+>/g, '').trim())
    expect(cells(row(1)).slice(-3)).toEqual(['1,000', '1,100', '▲+10.0%'])
    expect(cells(row(2)).slice(-3)).toEqual(['1,800', '1,890', '▲+5.0%'])
    expect(html).toContain('tput_per_gpu')                       // the note says what the figure is
  })

  it('renders a summary without throughput exactly as before: no throughput anywhere', () => {
    const { html } = details(v6(), TP4)
    for (const t of ['Throughput per GPU', 'Throughput error', 'tok/s/GPU']) expect(html).not.toContain(t)
  })

  it('recomputes throughput over the visible points and gates it on the role keys that carry it', () => {
    const pts = flattenPoints(v7())
    const tp4 = pts.filter((p) => p.sweepKey === TP4)
    expect(aggregatePair(tp4).all.mape.tput).toBeCloseTo(25 / 3, 9)
    expect(aggregatePair(tp4, 10).all.mape.tput).toBe('too few points')       // one role key, under the minimum
    expect(aggregatePair(pts.filter((p) => p.sweepKey !== TP4)).all.mape.tput).toBeUndefined()
  })

  it('sorts the model rows by throughput error, missing figures last', () => {
    const rows = buildRows(flattenPoints(v7()), new Set())
    const models = rows.filter((r) => r.level === 'model')
    const order = sortModelKeys(models, { key: 'tput_mape', dir: 1 }, 'all')
    expect(order[0]).toBe('deepseek-v4.1-flash')
  })
})

describe('throughput per GPU on the Details tab, by value (#251)', () => {
  const TP4 = 'deepseek-v4.1-flash|agentx|h200|dp1 · ep1 · pp1 · tp4 · fp4 · mtp'
  /** The v7 fixture with figures that can show: the minimum lowered, and a distinct published figure per metric. */
  const v7 = (min: number): Summary => {
    const s = JSON.parse(readFileSync(fileURLToPath(new URL('../testdata/render-fixture.v7.summary.json', import.meta.url)), 'utf8'))
    s.min_points = min
    s.headline.headline.ttft = { mape: 21.1, n: 9 }
    s.headline.headline.tpot = { mape: 12.2, n: 9 }
    s.headline.headline.tput = { mape: 7.7, n: 3 }
    s.headline.grades.G2.ttft = { mape: 4.4, n: 5 }
    s.headline.grades.G2.tpot = { mape: 5.5, n: 5 }
    s.headline.grades.G2.tput = { mape: 3.3, n: 3 }
    return validateSummary(s)
  }
  const page = (s: Summary, q = '') => render(<App summary={s} loadError={null} initialHash={`#/?view=details${q}`} />).html
  const strip = (h: string) => h.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()
  const cells = (row: string) => [...row.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)].map((m) => strip(m[1]!))
  /** The headline stat whose label starts with `label`: its value. */
  const stat = (h: string, label: string) => strip(h.match(new RegExp(`<div class="stat-value">([^<]*)</div><div class="stat-label">${label}`))![1]!)

  it('shows the published throughput figure and grade cell, each its own, and recomputes the tree and the slices', () => {
    const s = v7(1)
    const h = page(s)
    expect(stat(h, 'Throughput per GPU')).toBe('7.7%')
    expect(stat(h, 'Mean time per output token')).toBe('12.2%')
    const g2 = h.match(/<tr><th scope="row">G2[\s\S]*?<\/tr>/)![0]
    expect(cells(g2).slice(2, 5)).toEqual(['4.4%', '5.5%', '3.3%'])            // TTFT, TPOT, throughput
    const model = h.match(/<tr class="r0[^"]*"[^>]*>(?:(?!<\/tr>)[\s\S])*?deepseek-v4\.1-flash[\s\S]*?<\/tr>/)![0]
    expect(cells(model).slice(-2)).toEqual(['8.3%', '2.3%'])                   // the TP4 curve: errors 10, 5, 10; shapes 4.5455, 0
    const slices = page(s, '&by=model')
    const sliceRow = slices.match(/<tr[^>]*><td class="mono"><a href="#slice-deepseek-v4\.1-flash"[\s\S]*?<\/tr>/)![0]
    expect(cells(sliceRow).at(-1)).toBe('8.3%')
  })

  it('gates throughput on the role keys of the points that carry it, apart from the latencies', () => {
    const h = page(v7(2))                                // two role keys or more for a figure; throughput has one
    expect(stat(h, 'Mean time per output token')).toBe('12.2%')
    expect(stat(h, 'Throughput per GPU')).toBe('too few points')
    // and each grade's throughput on its own grade's throughput points
    const g2 = h.match(/<tr><th scope="row">G2[\s\S]*?<\/tr>/)![0]
    expect(cells(g2)[4]).toBe('too few points')
  })

  it('shows the fast estimate\'s throughput under the fast estimate, not the full run\'s', () => {
    const s = v7(1)
    for (const m of s.matrix) for (const w of m.rows) for (const g of w.rows) for (const t of g.rows) {
      if (`${m.model}|${w.label}|${g.label}|${t.label}` !== TP4) continue
      for (const p of t.rows) {
        const meas = p.measured!.tput_per_gpu!
        p.estimate = { ttft_ms: p.predicted!.ttft_ms, tpot_ms: p.predicted!.tpot_ms, tput_per_gpu: meas * 1.2 }
        p.estimate_error_pct = { ttft: p.error_pct!.ttft, tpot: p.error_pct!.tpot, tput: 20 }
      }
    }
    const h = page(s, `&mode=estimate&sel=${encodeURIComponent(TP4)}`)
    const row = h.match(/<tr[^>]*><td class="mono">1<\/td>[\s\S]*?<\/tr>/)![0]
    expect(cells(row).slice(-3)).toEqual(['1,000', '1,200', '▲ +20.0%'])
    const run = page(s, `&sel=${encodeURIComponent(TP4)}`).match(/<tr[^>]*><td class="mono">1<\/td>[\s\S]*?<\/tr>/)![0]
    expect(cells(run).slice(-3)).toEqual(['1,000', '1,100', '▲ +10.0%'])        // the full run is unchanged
  })

  it('says throughput is shown and never graded where the summary has it, and keeps the planned-feature line otherwise', () => {
    const with7 = strip(page(v7(1)))
    expect(with7).toContain('is shown beside TTFT and TPOT and is never part of a grade')
    expect(with7).not.toContain('throughput accuracy are planned')
    expect(strip(page(load('render-fixture.v6.summary.json')))).toContain('tail-latency and throughput accuracy are planned for a future release')
  })
})
