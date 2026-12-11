/**
 * The fronts on the decision-grades page: a per-case figure of the measured front beside the front BLIS alone predicts and the
 * front it predicts with the decision stage, the two aggregations, and the plain-words
 * definitions. These read what a visitor reads (the page's text and the figure's marks), not its markup. The fixture holds two
 * cases: the first has both variants, the second only BLIS alone.
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { SummaryLoadError, validateSummary } from './load'
import type { Summary } from './types'

const raw = (): Record<string, any> =>
  JSON.parse(readFileSync(fileURLToPath(new URL('../testdata/render-fixture.v5.fronts.summary.json', import.meta.url)), 'utf8'))

function html(summary: Summary): string {
  const spy = vi.spyOn(console, 'error').mockImplementation(() => {})
  const out = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?view=details" />)
  spy.mockRestore()
  return out
}
const text = (h: string) => h.replace(/<br\s*\/?>/g, ' ').replace(/<[^>]+>/g, ' ').replace(/&#x27;/g, "'").replace(/\s+/g, ' ')
const decisions = (h: string) => h.slice(h.indexOf('Decision grades</h2>'), h.indexOf('</section>', h.indexOf('Decision grades</h2>')))
const panels = (h: string) => decisions(h).split('<figure').slice(1)
const count = (s: string, cls: string) => (s.match(new RegExp(`class="dec-mark dec-${cls}"`, 'g')) ?? []).length

describe('the definitions', () => {
  const t = text(decisions(html(validateSummary(raw()))))
  it('say in plain words what a front, front F1, configuration order and front distance are, each with an example', () => {
    for (const w of ['Front', 'Front F1', 'Configuration order', 'Front distance']) expect(t).toContain(w)
    expect(t).toContain('no other point of the case beats by more than 5 percent on every objective')
    expect(t).toContain('precision 0.75, recall 0.75 and F1 0.75')
    expect(t).toContain('7 of 10 such pairs named correctly is 0.70')
    expect(t).toContain('output tokens per second per request: one over the P90 time per output token')
  })
})

describe('the two aggregations', () => {
  it('are both shown, each said in words, with the same three grades', () => {
    const d = decisions(html(validateSummary(raw())))
    const t = text(d)
    expect(t).toContain('Mean over model–GPU groups')
    expect(t).toContain('Pooled over cases')
    expect(t).toContain('share of all the cases')
    expect(d.match(/aria-label="decision grades: pooled over cases, /g)).toHaveLength(3)
    expect(d.match(/aria-label="decision grades: mean over model-GPU groups, /g)).toHaveLength(3)
  })

  it('show only the group mean when the summary has no pooled block', () => {
    const doc = raw()
    delete doc.decisions.pooled
    const t = text(decisions(html(validateSummary(doc))))
    expect(t).toContain('Mean over model–GPU groups')
    expect(t).not.toContain('Pooled over cases')
  })
})

describe('the front figure', () => {
  const h = html(validateSummary(raw()))
  const [measured, blis, stage] = panels(h)

  it('draws the measured front, BLIS alone and the stage side by side, XI first', () => {
    expect(panels(h)).toHaveLength(3)
    expect(measured).toContain('Measured front')
    expect(blis).toContain('BLIS alone')
    expect(stage).toContain('With decision stage')
    expect(measured).toContain('XI front')
  })

  it('marks a point by whether the measured and the predicted front hold it', () => {
    // measured XI front {1,2,3,4,5}; BLIS alone {1,2,5,7}; stage {1,2,3,4,5}
    expect(count(measured!, 'both')).toBe(5)
    expect(count(blis!, 'both')).toBe(3)
    expect(count(blis!, 'extra')).toBe(1)
    expect(count(blis!, 'missed')).toBe(2)
    expect(count(stage!, 'both')).toBe(5)
    expect(count(stage!, 'extra') + count(stage!, 'missed')).toBe(0)
  })

  it("gives each point's configuration, concurrency and measured figures on hover and to a screen reader", () => {
    expect(blis).toContain('vllm|tp8ep8, concurrency 16: 2400 tokens/s per GPU, interactivity 35.0, P90 TTFT 0.900 s (measured); on the measured and the predicted front')
    expect(blis).toContain('vllm|PD[1xP:tp8ep1+1xD:tp8ep8dpa], concurrency 16')
    expect(blis).toContain('on the predicted front only')
    expect(blis).toContain('on the measured front only')
    expect((blis!.match(/<title>/g) ?? []).length).toBe(9)
    expect((blis!.match(/tabindex="0"/g) ?? []).length).toBe(9)       // every point can be reached from the keyboard
  })

  it('shows the predicted front of each variant but no grade of the case: a grade is published only as an aggregate', () => {
    for (const panel of [blis!, stage!]) expect(text(panel)).not.toMatch(/F1|order \d|distance \d/)
  })

  it('offers the four fronts and the cases as controls', () => {
    const d = decisions(h)
    for (const f of ['XI', 'XT', 'IT', 'XIT']) expect(d).toContain(`aria-pressed="${f === 'XI'}"`)
    expect(d).toContain('aria-label="decision case"')
    expect(text(d)).toContain('qwen3.5 · h200 · fp8 · 1024→1024')
  })

  it('says so, and draws two panels, for a case the stage did not answer', () => {
    const doc = raw()
    doc.decisions.cases.reverse()
    const d = decisions(html(validateSummary(doc)))
    expect(panels(html(validateSummary(doc)))).toHaveLength(2)
    expect(text(d)).toContain('The decision stage did not answer this case.')
  })
})

describe('configuration order under the minimum number of groups', () => {
  const d = decisions(html(validateSummary(raw())))
  const orderTable = (agg: string) => {
    const i = d.indexOf(`aria-label="decision grades: ${agg}, configuration order"`)
    return d.slice(i, d.indexOf('</table>', i))
  }

  it('is not a headline in either aggregation: no cell of its table shows a figure', () => {
    for (const agg of ['mean over model-GPU groups', 'pooled over cases']) {
      const t = text(orderTable(agg))
      expect(t).toContain('too few groups')
      expect(t).not.toMatch(/\b\d\.\d\d\b/)
      expect((t.match(/too few groups/g) ?? []).length).toBe(10)           // five rows, two variants
    }
  })

  it('is shown beside it as a descriptive row, labelled, with its groups, ordered pairs and interval', () => {
    const i = d.indexOf('aria-label="configuration order, descriptive, pooled over cases"')
    const t = text(d.slice(i, d.indexOf('</table>', i)))
    expect(t).toContain('descriptive: fewer than 10 model–GPU groups; not a headline')
    expect(t).toContain('0.82 (0.70 to 0.92) 7 groups · 56 ordered pairs · 9 cases')         // BLIS alone, XI
    expect(t).toContain('0.89 (0.77 to 0.99) 7 groups · 56 ordered pairs · 9 cases')         // the stage, XI
    for (const f of ['XI', 'XT', 'IT', 'XIT']) expect(t).toContain(f)
    expect(t).toContain('no ordered pair')                                                    // the stage has none on XIT here
  })

  it('has no descriptive row when the summary gives none, and the label is then absent', () => {
    const doc = raw()
    delete doc.decisions.order_descriptive
    expect(html(validateSummary(doc))).not.toContain('not a headline')
  })

  it('fails loud in the loader on a descriptive figure without its counts', () => {
    const doc = raw()
    delete doc.decisions.order_descriptive.blis.XI.pairs
    expect(() => validateSummary(doc)).toThrow(/order_descriptive\.blis\.XI/)
  })

  it('loads descriptive front F1 and front distance, and fails loud on one without its counts or of an unknown grade', () => {
    const blk = { mean: 0.74, lo: 0.6, hi: 0.85, n_groups: 8, n_cases: 17, undefined: 0 }
    const doc = raw()
    doc.decisions.pooled_descriptive = { blis: { XI: { f1: { ...blk }, distance: { ...blk, mean: 0.1, lo: 0.02, hi: 0.2 } } } }
    expect(validateSummary(doc).decisions?.pooled_descriptive?.blis?.XI?.f1?.mean).toBe(0.74)
    const noCount = raw()
    noCount.decisions.pooled_descriptive = { blis: { XI: { f1: { ...blk, n_cases: undefined } } } }
    expect(() => validateSummary(noCount)).toThrow(/pooled_descriptive\.blis\.XI\.f1/)
    const odd = raw()
    odd.decisions.pooled_descriptive = { blis: { XI: { order: { ...blk } } } }
    expect(() => validateSummary(odd)).toThrow(/not a descriptive grade/)
  })
})

describe('the points of a case, for a reader who does not use the figure', () => {
  const d = decisions(html(validateSummary(raw())))
  const table = d.slice(d.indexOf('aria-label="points of qwen3.5|h200|fp8|1024x1024"'))
  const rows = table.slice(0, table.indexOf('</table>')).split('<tr>').slice(2)

  it('has a row for each point with its configuration, concurrency, measured and predicted figures', () => {
    expect(rows).toHaveLength(9)
    const t = text(rows[1]!)
    expect(t).toContain('vllm|tp8ep8')
    expect(t).toContain('16')
    expect(t).toContain('2400')
    expect(t).toContain('2300')                       // predicted throughput
    expect(text(rows[6]!)).toMatch(/PD\[1xP:tp8ep1\+1xD:tp8ep8dpa\] 4 500 70\.0 0\.600 — — —/)   // no prediction: dashes
  })

  it('says for each point whether it is on the measured, BLIS-alone and stage front of the chosen front', () => {
    // XI: measured {1,2,3,4,5}, BLIS alone {1,2,5,7}, stage {1,2,3,4,5}
    const cells = rows.map((r) => [...r.matchAll(/<td>(yes|no|—)<\/td>/g)].map((m) => m[1]))
    expect(cells.map((c) => c[0]).join(',')).toBe('no,yes,yes,yes,yes,yes,no,no,no')
    expect(cells.map((c) => c[1]).join(',')).toBe('no,yes,yes,no,no,yes,no,yes,no')
    expect(cells.map((c) => c[2]).join(',')).toBe('no,yes,yes,yes,yes,yes,no,no,no')
  })

  it('is a table a screen reader can navigate: a caption-less table with a label, column headers and row headers', () => {
    expect(table).toContain('<th scope="col">configuration</th>')
    expect(table).toContain('<th scope="row">vllm|tp8ep8</th>')
  })
})

describe('the readout and the marks', () => {
  const d = decisions(html(validateSummary(raw())))
  it('has a readout for sighted keyboard and mouse users that says how to use it, and that a screen reader does not read twice', () => {
    expect(text(d)).toContain('Hover over or focus a point')
    const readout = d.slice(d.indexOf('class="dec-readout"') - 5, d.indexOf('</p>', d.indexOf('class="dec-readout"')))
    expect(readout).toContain('aria-hidden="true"')            // each mark already carries its text as its label
    expect(readout).not.toContain('aria-live')
    expect(d).not.toContain('role="status"')
  })
  it('gives each mark its text once: as its label', () => {
    const mark = panels(html(validateSummary(raw())))[1]!.match(/<g[^>]*class="dec-mark[^>]*>/)![0]
    expect(mark).toContain('aria-label=')
    expect((mark.match(/aria-live|aria-describedby/g) ?? []).length).toBe(0)
  })
  it('gives each mark a focus ring of its own, drawn as a shape, because an outline on an SVG group does not show in every browser', () => {
    expect((panels(html(validateSummary(raw())))[1]!.match(/class="dec-ring"/g) ?? []).length).toBe(9)
  })
})

describe('when the stage answers fewer cases than BLIS alone is graded on', () => {
  it('says so beside both aggregations, with the two counts', () => {
    const doc = raw()
    doc.decisions.counts.cases = 21
    doc.decisions.counts.stage_cases = 18
    const t = text(decisions(html(validateSummary(doc))))
    expect(t.match(/The decision stage answered 18 of the 21 cases/g)).toHaveLength(2)
    expect(t).toContain('a chip the stage\'s training table does not hold, or a model with no catalog graph')
    expect(t).toContain('graded for BLIS alone')
  })
  it('says nothing when the stage answered them all', () => {
    const doc = raw()
    doc.decisions.counts.stage_cases = doc.decisions.counts.cases
    expect(text(decisions(html(validateSummary(doc))))).not.toContain('The decision stage answered')
  })
})

describe('no grade of one case', () => {
  it('is on the page: no table of the grades of each case, and the summary the page reads holds none', () => {
    const doc = raw()
    expect(doc.decisions.cases.every((c: Record<string, unknown>) => !('grades' in c))).toBe(true)
    const d = decisions(html(validateSummary(doc)))
    expect(d).not.toContain('decision grades of each case')
    expect(text(d)).toContain('qwen3.5 · h200 · fp8 · 1024→1024')        // the cases themselves are still drawn
  })
})

describe('a malformed case fails loud in the loader', () => {
  const broken = (edit: (c: Record<string, any>) => void) => () => {
    const doc = raw()
    edit(doc.decisions.cases[0])
    return validateSummary(doc)
  }
  it('names a front point that is not a point of the case, and a missing field', () => {
    expect(broken((c) => (c.fronts.XI.blis = [99]))).toThrow(SummaryLoadError)
    expect(broken((c) => (c.fronts.XI.blis = [99]))).toThrow(/fronts\.XI\.blis/)
    expect(broken((c) => delete c.points)).toThrow(/points/)
  })
  it('and a pooled figure of the wrong type', () => {
    const doc = raw()
    doc.decisions.pooled.blis.XI.f1.mean = 'high'
    expect(() => validateSummary(doc)).toThrow(/pooled\.blis\.XI\.f1\.mean/)
  })
})
