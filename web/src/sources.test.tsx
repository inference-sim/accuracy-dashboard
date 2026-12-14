/**
 * The sources page (data/latest/funnel.json, funnel.py): a table with a row per source and its lanes, taken from the data. The
 * fixture is written by orchestrator/baseline/test_funnel.py (test_the_web_fixture_is_what_funnel_py_writes), so producer and
 * consumer cannot drift.
 */
import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { Sources } from './components/Sources'
import { FunnelLoadError, FunnelNotPublished, fetchFunnel, shouldFetchFunnel, sourceRows, unscoredReasons, validateFunnel, type FunnelDoc } from './sources'
import { parseRoute, routeToHash } from './route'

const raw = JSON.parse(readFileSync(fileURLToPath(new URL('../testdata/funnel-2.fixture.json', import.meta.url)), 'utf8'))
const DOC = validateFunnel(raw)
const clone = () => JSON.parse(JSON.stringify(raw))
const html = (doc: FunnelDoc | null, error: string | null = null) => renderToStaticMarkup(<Sources doc={doc} error={error} />)

describe('the Sources page', () => {
  const rowsOf = (h: string) => [...h.matchAll(/<tr[^>]*>(.*?)<\/tr>/g)].map((m) => m[1]!)
  const tableOf = (h: string) => h.slice(h.indexOf('<table'), h.indexOf('</table>'))

  it('has one table row per source in the data, with its lanes after it, and none for a training-only source', () => {
    const h = tableOf(html(DOC))
    const names = rowsOf(h).slice(1).map((r) => r.replace(/<[^>]+>/g, ' ').trim().split(/\s+/)[0])
    expect(names).toEqual(sourceRows(DOC).map((r) => r.lane ?? r.source))
    expect(html(DOC)).not.toContain('vllm-ci-perf')
    expect(html(DOC)).not.toContain('training')
    expect(html(DOC)).not.toContain('D9')
  })

  it('shows a source that has no data as a row of zeros', () => {
    const d = clone()
    d.funnels.configiq.stages = { rows_held: 0, units: 0, in_scope: 0, recoverable: null, scored: 0 }
    for (const k of ['g5', 'failed', 'no_outcome', 'withheld']) d.funnels.configiq[k] = {}
    d.funnels.configiq.scored_by_grade = {}
    const h = tableOf(html(validateFunnel(d)))
    expect(rowsOf(h).some((r) => r.includes('configiq'))).toBe(true)
  })

  it('says it is loading, and shows a load error as it is', () => {
    expect(html(null)).toContain('Loading the per-source funnels')
    expect(html(null, 'funnel.json answered 404')).toContain('funnel.json answered 404')
  })

  it('is a tab of the app, opened by view=sources and linkable', () => {
    const r = parseRoute('#/?view=sources')
    expect(r.view).toBe('sources')
    expect(routeToHash(r)).toBe('#/?view=sources')
    const h = renderToStaticMarkup(<App summary={null} loadError={null} initialHash="#/?view=sources" funnel={DOC} />)
    expect(h).toContain('sources-table')
  })
})

describe('the funnel data', () => {
  it('lists the reasons of the unscored units largest first', () => {
    const f = DOC.funnels.inferencex!
    const r = unscoredReasons(f)
    expect(r.map((x) => x.units)).toEqual([...r.map((x) => x.units)].sort((a, b) => b - a))
    expect(r.reduce((n, x) => n + x.units, 0)).toBe(f.stages.in_scope - f.stages.scored - f.provisional.units)
  })

  it('refuses a wrong format and a missing part', () => {
    const bad = (mut: (d: any) => void, msg: RegExp) => {
      const d = clone()
      mut(d)
      expect(() => validateFunnel(d)).toThrow(msg)
    }
    bad((d) => (d.format = 'funnel-1'), /renders funnel-2/)
    bad((d) => (d.funnels = {}), /no funnels/)
    bad((d) => delete d.funnels.inferencex.g5, /lacks "g5"/)
    expect(() => validateFunnel(null)).toThrow(FunnelLoadError)
  })

  it('fetches only when the Sources tab is open and nothing is held, and reports a non-OK answer', async () => {
    expect(shouldFetchFunnel('sources', null, null, true)).toBe(true)
    expect(shouldFetchFunnel('classes', null, null, true)).toBe(false)
    expect(shouldFetchFunnel('sources', DOC, null, true)).toBe(false)
    expect(shouldFetchFunnel('sources', null, 'x', true)).toBe(false)
    expect(shouldFetchFunnel('sources', null, null, false)).toBe(false)
    await expect(fetchFunnel((async () => ({ ok: false, status: 404 })) as unknown as typeof fetch)).rejects.toThrow(/404/)
    await expect(fetchFunnel((async () => ({ ok: true, json: async () => raw })) as unknown as typeof fetch)).resolves.toMatchObject({ format: 'funnel-2' })
  })

  it('treats a 200 text/html answer for the funnel (an SPA host serving index.html for a missing file) as not published, and still refuses a bad document', async () => {
    const page = (async () => ({ ok: true, status: 200, json: async () => { throw new SyntaxError('Unexpected token <') } })) as unknown as typeof fetch
    await expect(fetchFunnel(page)).rejects.toBeInstanceOf(FunnelNotPublished)
    const bad = (async () => ({ ok: true, json: async () => ({ format: 'funnel-1' }) })) as unknown as typeof fetch
    expect(await fetchFunnel(bad).catch((e: unknown) => e)).not.toBeInstanceOf(FunnelNotPublished)
  })
})

describe('InferenceX coverage on the Sources page (v0.4.2)', () => {
  const reg = (chips?: { chip: string; points: number; graded: number }[]) => ({
    format: 'classes-1', generated_at: 'x', snapshot_id: 's',
    classes: [{
      id: 'inferencex', label: 'InferenceX, regular recipes', kind: 'regular', interim: false, note: '', grades: {}, accuracy_by_grade: {},
      counts: { points: 0, scored: 0, refused: 0, failed: 0, withheld: 0 }, refusals: [], substitutions: [], provenance: { command: '', heads: {}, pulled_at: '' },
      engines: [
        { engine: 'vllm', points: 100, graded: 60, grades: {} }, { engine: 'sglang', points: 50, graded: 10, grades: {} },
        { engine: 'trt', points: 40, graded: 0, grades: {} }, { engine: 'dynamo-vllm', points: 7, graded: 0, grades: {} },
        { engine: 'dynamo-trt', points: 5, graded: 0, grades: {} }, { engine: 'atom', points: 3, graded: 0, grades: {} },
      ],
      ...(chips ? { chips: chips.map((c) => ({ ...c, grades: {} })) } : {}),
    }],
  }) as unknown as import('./classes').ClassesDoc
  const html = (classes: import('./classes').ClassesDoc | null) =>
    renderToStaticMarkup(<Sources doc={DOC} error={null} classes={classes} />)
  const text = (h: string) => h.replace(/<[^>]+>/g, ' ').replace(/&#x27;/g, "'").replace(/\s+/g, ' ')

  /** The fixture with InferenceX out-of-scope units added: 4 more units, excluded before scoring. */
  const withExcluded = (): FunnelDoc => {
    const d = clone()
    const ix = d.funnels.inferencex
    ix.stages.units += 4
    ix.excluded = { amd_or_tpu: 2, 'engine_unsupported:trt': 1, 'engine_unsupported:atom': 1 }
    return validateFunnel(d)
  }
  /** The units the "why not scored" card lists, read from its rows. */
  const listed = (h: string) => [...h.matchAll(/<li><span>[\s\S]*?<\/span><span class="num">([\d,]+)<\/span><\/li>/g)]
    .reduce((a, m) => a + Number(m[1]!.replace(/,/g, '')), 0)

  it('states InferenceX\'s scored share from the funnel, and how many of the rest are out of scope', () => {
    const ix = DOC.funnels.inferencex!.stages
    const pct = Math.round((100 * ix.scored) / ix.units)
    expect(text(html(null))).toContain(`${ix.scored.toLocaleString('en-US')} of ${ix.units.toLocaleString('en-US')} InferenceX points scored (${pct}%).`)
    const h = text(renderToStaticMarkup(<Sources doc={withExcluded()} error={null} classes={null} />))
    expect(h).toContain(`Of the ${ix.units + 4 - ix.scored} not scored, 4 are out of scope and ${ix.units - ix.scored} in scope are refused`)
    expect(h).toContain('none is approximated')
  })

  it('lists every point not scored: its rows add up to units minus scored, out of scope and in scope', () => {
    for (const doc of [DOC, withExcluded()]) {
      const ix = doc.funnels.inferencex!.stages
      const h = renderToStaticMarkup(<Sources doc={doc} error={null} classes={null} />)
      expect(listed(h)).toBe(ix.units - ix.scored)
      expect(text(h)).toContain(`Why the rest are not scored ${(ix.units - ix.scored).toLocaleString('en-US')} points`)
    }
    const h = text(renderToStaticMarkup(<Sources doc={withExcluded()} error={null} classes={null} />))
    expect(h).toContain('Out of scope · 4')
    expect(h).toContain('an AMD or TPU chip 2')
    expect(h).toContain("no BLIS engine for the run's engine ( trt , atom ) 2")
  })

  it('draws scored over total by GPU, largest first, and by engine grouped as vLLM, SGLang, TensorRT-LLM, Dynamo and the rest', () => {
    const h = text(html(reg([{ chip: 'h100', points: 30, graded: 20 }, { chip: 'b200', points: 90, graded: 45 }])))
    expect(h.indexOf('B200 45 / 90')).toBeGreaterThan(-1)
    expect(h.indexOf('B200')).toBeLessThan(h.indexOf('H100 20 / 30'))
    expect(h).toContain('vLLM 60 / 100')
    expect(h).toContain('SGLang 10 / 50')
    expect(h).toContain('TensorRT-LLM 0 / 40')
    expect(h).toContain('Dynamo (any) 0 / 12')       // dynamo-vllm 7 + dynamo-trt 5
    expect(h).toContain('Other 0 / 3')
    expect(h.indexOf('Other 0 / 3')).toBeGreaterThan(h.indexOf('Dynamo (any)'))   // the rest last
  })

  it('leaves out a split classes.json does not carry, never drawing it empty', () => {
    expect(html(reg())).not.toContain('By GPU')
    expect(html(reg())).toContain('By engine')
    expect(html(null)).not.toContain('By engine')
  })

  it('groups the in-scope G5 refusals by reason with each code\'s meaning, adding up to the funnel\'s G5 units', () => {
    const h = text(html(null))
    const g5 = DOC.funnels.inferencex!.g5
    expect(listed(html(null))).toBe(Object.values(g5).reduce((a, b) => a + b, 0))
    expect(h).toContain("engine_unsupported : no BLIS engine for the run's engine, a router BLIS does not host")
    expect(h).toContain('row_differs 1')                // a code in no group is shown on its own
  })
})
