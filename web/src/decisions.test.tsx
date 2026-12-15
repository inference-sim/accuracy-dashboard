/**
 * The decision grades: a section beside the closeness figures with the front F1, the configuration order and the front
 * distance, for BLIS. The fitted decision stage (the removed `blis front` command) is gone: only `blis` is shown, and an
 * older snapshot's `stage`/`artifact` are ignored. These tests read what a visitor reads (the page's text), not its markup.
 * The fixture holds one approximate figure (IT order) and one distance with undefined cases (XT).
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { ACCEPTED_SCHEMA_VERSIONS, SummaryLoadError, validateSummary } from './load'
import { formatScore, shortHash } from './format'
import { GLOSSARY } from './glossary'
import type { Summary } from './types'

const raw = (name: string): Record<string, any> =>
  JSON.parse(readFileSync(fileURLToPath(new URL(`../testdata/${name}`, import.meta.url)), 'utf8'))
const v5 = () => validateSummary(raw('render-fixture.v5.decisions.summary.json'))
const v3 = () => validateSummary(raw('render-fixture.v3.summary.json'))

function render(summary: Summary): { text: string; html: string; errors: string[] } {
  const errors: string[] = []
  const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
    errors.push(a.map(String).join(' '))
  })
  const html = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?view=details" />)
  spy.mockRestore()
  return { html, errors, text: html.replace(/<br\s*\/?>/g, ' ').replace(/<[^>]+>/g, ' ').replace(/&#x27;/g, "'").replace(/\s+/g, ' ') }
}

/** The text of the decision section only. */
const section = (html: string) => {
  const i = html.indexOf('Decision grades</h2>')
  const j = html.indexOf('</section>', i)
  return html
    .slice(i, j)
    .replace(/<br\s*\/?>/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, ' ')
}

describe('a version 5 snapshot', () => {
  it('is accepted, renders with no console errors, and shows no NaN, undefined or null', () => {
    expect(ACCEPTED_SCHEMA_VERSIONS).toContain(5)
    const { html, text, errors } = render(v5())
    expect(errors.join('\n')).toBe('')
    expect(text).not.toContain('NaN')
    expect(text).not.toMatch(/\bnull\b/)
    // "4 not defined" is the page's own count of cases with no defined distance; the word undefined is a bug
    expect(text).not.toMatch(/undefined/)
    expect(html).toContain('Decision grades')
  })

  it('still renders the closeness figures and the rest of the v3 page', () => {
    const { text } = render(v5())
    expect(text).toContain('Mean time to first token, G1 to G4')
    expect(text).toContain('Accuracy by model')
  })

  it('shows the figures with their intervals and counts', () => {
    const t = section(render(v5()).html)
    // BLIS, XI front F1: 0.71 over 34 groups and 61 cases, interval 0.65 to 0.77
    expect(t).toContain('0.71 (0.65 to 0.77) 34 groups · 61 cases')
    // the all-points reference and the parts sit under the F1
    expect(t).toContain('all points 0.52 · precision 0.70 · recall 0.76')
    // configuration order and front distance are there too
    expect(t).toContain('configuration order')
    expect(t).toContain('front distance')
    expect(t).toContain('mean of the four fronts')
    for (const f of ['XI', 'XT', 'IT', 'XIT']) expect(t).toContain(f)
  })

  it('withholds a figure over too few groups, naming that reason, and still shows its counts', () => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    Object.assign(doc.decisions.variants.blis.XI.f1, { mean: null, lo: null, hi: null, reason: 'too few groups', n_groups: 7, n_cases: 11 })
    const t = section(render(validateSummary(doc)).html)
    expect(t).toContain('too few groups 7 groups · 11 cases')
  })

  it('marks an interval over fewer than 30 groups as approximate, and not one over more', () => {
    const t = section(render(v5()).html)
    expect(t).toContain('0.69 (0.58 to 0.80) approximate 12 groups · 22 cases')
    // the mean row of that grade carries it too, since it averages that figure
    expect(t.match(/approximate 12 groups/g)).toHaveLength(2)
    expect(t.match(/approximate/g)!.length).toBe(2 + 1) // the two figures and the sentence that defines the word
    // the 34-group figures carry no such mark beside them
    expect(t).not.toContain('0.71 (0.65 to 0.77) approximate')
  })

  it('counts the cases whose distance is undefined', () => {
    const t = section(render(v5()).html)
    expect(t).toContain('31 groups · 57 cases · 4 not defined')
  })

  it('shows the dominance tolerance and names no decision stage or artifact', () => {
    const t = section(render(v5()).html)
    expect(t).toContain('ε = 0.05')
    expect(t).not.toContain('decision stage')
    expect(t).not.toContain('training data')         // the stage artifact's pin clause is gone
    expect(t).not.toContain('With decision stage')
  })

  it('says what the numbers cover', () => {
    const t = section(render(v5()).html)
    expect(t).toContain('anchor units only')
    expect(t).toContain('single-turn runs only')
    expect(t).toContain('95 percent bootstrap interval over groups')
  })

  it('ignores an older snapshot\'s stage variant and artifact, rendering BLIS alone', () => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    expect(doc.decisions.variants.stage).toBeDefined()   // the v5 fixture still carries a stage variant
    const t = section(render(validateSummary(doc)).html)
    expect(t).not.toContain('With decision stage')
    expect(t).toContain('0.71 (0.65 to 0.77) 34 groups · 61 cases')   // the BLIS figure still renders
  })

  it('shows a withheld block whose mean is null even with no reason given', () => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    Object.assign(doc.decisions.variants.blis.XI.f1, { mean: null, lo: null, hi: null })
    expect(section(render(validateSummary(doc)).html)).toContain('not defined 34 groups · 61 cases')
  })

  it('renders the same decisions on version 3 when the block is present (the block, not the version, drives it)', () => {
    const doc = raw('render-fixture.v3.summary.json')
    doc.decisions = raw('render-fixture.v5.decisions.summary.json').decisions
    expect(render(validateSummary(doc)).html).toContain('Decision grades')
  })
})

describe('a summary without decisions', () => {
  it('shows no decision section and no error', () => {
    const r = render(v3())
    expect(r.errors.join('\n')).toBe('')
    expect(r.text).not.toContain('Decision grades')
    expect(r.text).not.toContain('front F1')
  })

  it('a version 5 summary with no decisions block also shows none', () => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    delete doc.decisions
    const r = render(validateSummary(doc))
    expect(r.errors.join('\n')).toBe('')
    expect(r.text).not.toContain('Decision grades')
  })
})

describe('a malformed decisions block fails loud in the loader', () => {
  const broken = (edit: (d: Record<string, any>) => void) => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    edit(doc.decisions)
    return () => validateSummary(doc)
  }

  it('on a missing field', () => {
    const f = broken((d) => delete d.epsilon)
    expect(f).toThrow(SummaryLoadError)
    expect(f).toThrow(/decisions\.epsilon/)
  })

  it('on a block that is not an object, and on one missing a front or a grade', () => {
    expect(broken((d) => (d.variants = null))).toThrow(/decisions\.variants/)
    expect(broken((d) => delete d.variants.blis.IT)).toThrow(/decisions\.variants\.blis\.IT/)
    expect(broken((d) => delete d.variants.blis.mean.order)).toThrow(/decisions\.variants\.blis\.mean\.order/)
  })

  it('on a figure of the wrong type', () => {
    expect(broken((d) => (d.variants.blis.XI.f1.mean = '0.7'))).toThrow(/f1\.mean/)
    expect(broken((d) => (d.variants.blis.XI.f1.approximate = 'yes'))).toThrow(/f1\.approximate/)
    expect(broken((d) => delete d.variants.blis.XI.f1.n_groups)).toThrow(/f1\.n_groups/)
  })
})

describe('versions', () => {
  it('rejects a version this build does not render, and names the ones it does', () => {
    const doc = raw('render-fixture.v5.decisions.summary.json')
    doc.schema_version = 9
    expect(() => validateSummary(doc)).toThrow(/versions 1, 2, 3, 5/)
  })

  it('reads versions 1, 2 and 3 as before', () => {
    for (const f of ['render-fixture.summary.json', 'render-fixture.v2.summary.json', 'render-fixture.v3.summary.json']) {
      expect(() => validateSummary(raw(f))).not.toThrow()
    }
  })
})

describe('formatting and glossary', () => {
  it('formats a score at two decimals, and a missing one as a dash', () => {
    expect(formatScore(0.7)).toBe('0.70')
    expect(formatScore(null)).toBe('—')
    expect(formatScore(NaN)).toBe('—')
  })

  it('shortens a hash and drops its prefix', () => {
    expect(shortHash('sha256:5d41402abc4b2a76')).toBe('5d41402a')
    expect(shortHash(null)).toBe('—')
  })

  it('has a plain definition for each decision term', () => {
    for (const k of ['decisionF1', 'decisionOrder', 'decisionDistance', 'decisionFront']) {
      expect(GLOSSARY[k]!.definition.length).toBeGreaterThan(40)
    }
  })
})
