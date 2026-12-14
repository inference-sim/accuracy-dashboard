/**
 * The classes page (data/latest/classes.json; docs/m3/classes/README.md): every class is its own card with its own counts, a
 * reconstructed or provisional class carries its tag, a figure under the minimum reads "too few points", and the page never adds
 * one class's points into another's. The inputs are synthetic (X12); the committed classes.json is also validated and rendered.
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { Classes, PROVISIONAL_WHY } from './components/Classes'
import { ClassesLoadError, fetchClasses, headlineOf, shouldFetchClasses, validateClasses, type ClassEntry, type ClassesDoc } from './classes'
import { parseRoute, routeToHash } from './route'

const fig = (n: number, mape: number | 'too few points', med: number | 'too few points' | null = null) => ({ n, mape, signed_median: med })
const none = { ttft: fig(0, 'too few points'), tpot: fig(0, 'too few points') }

function entry(over: Partial<ClassEntry>): ClassEntry {
  return {
    id: 'x',
    label: 'X',
    kind: 'regular',
    interim: false,
    note: 'a note',
    counts: { points: 10, scored: 4, refused: 6, failed: 0, withheld: 0 },
    grades: { G1: 0, G2: 0, G3: 0, G4: 4, G5: 6 },
    accuracy_by_grade: { G1: none, G2: none, G3: none, G4: { ttft: fig(4, 'too few points'), tpot: fig(4, 'too few points') } },
    refusals: [{ code: 'field_not_modelled', subject: 'moe_runner_backend', points: 6 }],
    substitutions: [],
    provenance: { command: 'make it', heads: { harness: 'abcdef0123456789abcdef' }, pulled_at: '2026-11-16' },
    ...over,
  }
}

const DOC: ClassesDoc = {
  format: 'classes-1',
  generated_at: '2026-11-18T00:00:00Z',
  snapshot_id: 'snap',
  classes: [
    entry({
      id: 'inferencex',
      label: 'InferenceX, regular recipes',
      counts: { points: 20000, scored: 199, refused: 19801, failed: 0, withheld: 0 },
      grades: { G1: 0, G2: 0, G3: 0, G4: 199, G5: 19801 },
      accuracy_by_grade: { G1: none, G2: none, G3: none, G4: { ttft: fig(199, 25.7), tpot: fig(199, 24.0) } },
      engines: [
        { engine: 'sglang', points: 100, graded: 0, grades: { G5: 100 }, note: 'Not scored in this run; see the SGLang card, not added here.' },
        { engine: 'vllm', points: 19900, graded: 199, grades: { G4: 199, G5: 19701 } },
      ],
    }),
    entry({
      id: 'inferencex-reconstructed',
      label: 'Llama-3.3-70B points',
      kind: 'reconstructed',
      interim: true,
      counts: { points: 213, scored: 213, refused: 0, failed: 0, withheld: 0 },
      grades: { G1: 0, G2: 0, G3: 0, G4: 213, G5: 0 },
      accuracy_by_grade: { G1: none, G2: none, G3: none, G4: { ttft: fig(213, 22.3, -3.2), tpot: fig(213, 15.1, 1.5) } },
      refusals: [],
      substitutions: [{ kind: 'client_difference', subject: 'send_gap', detail: 'closed loop', points: 213 }],
    }),
    entry({
      id: 'configiq',
      label: 'Red Hat configiq',
      kind: 'provisional',
      anchor: true,
      counts: { points: 30, scored: 12, refused: 18, failed: 0, withheld: 0 },
      grades: { G1: 0, G2: 0, G3: 12, G4: 0, G5: 10 },
      accuracy_by_grade: {
        G1: { tpot: fig(0, 'too few points'), itl: fig(0, 'too few points') },
        G2: { tpot: fig(0, 'too few points'), itl: fig(0, 'too few points') },
        G3: { tpot: fig(12, 21.8, 1), itl: fig(12, 20.7, -14.1) },
        G4: { tpot: fig(0, 'too few points'), itl: fig(0, 'too few points') },
      },
      refusals: [],
      partition: 'anchor-only (D9): every row is an anchor row; none is withheld as a test split',
      plain_line: 'The remaining rows wait on dataset clarifications from the configiq team.',
      figure_notes: { ttft: "first-token time awaits the team's definition" },
      by_model: [
        { model: 'm/a', scored: 9, gap: null, accuracy: { tpot: fig(9, 'too few points'), itl: fig(9, 'too few points') } },
        { model: 'm/gemma', scored: 12, gap: 'model-side gap in our simulator', accuracy: { tpot: fig(12, 54.8, 3), itl: fig(12, 56.8, -2) } },
      ],
      substitutions: [{ kind: 'estimated', subject: 'engine.max_model_len', detail: '', points: 12 }],
    }),
  ],
}

function render(el: React.ReactElement): { html: string; errors: string[] } {
  const errors: string[] = []
  const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
    errors.push(a.map(String).join(' '))
  })
  const html = renderToStaticMarkup(el)
  spy.mockRestore()
  return { html, errors }
}
const card = (html: string, id: string) => html.match(new RegExp(`<section class="classcard[^"]*" id="class-${id}"[\\s\\S]*?</section>`))![0]
const text = (h: string) => h.replace(/<[^>]+>/g, ' ').replace(/&#x27;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ')

describe('the classes page', () => {
  it('renders every class as its own card, with no console error and no NaN or undefined', () => {
    const { html, errors } = render(<Classes doc={DOC} error={null} />)
    expect(errors).toEqual([])
    expect(html).not.toMatch(/NaN|undefined|>null</)
    expect([...html.matchAll(/<section class="classcard/g)]).toHaveLength(3)
  })

  it("keeps each class's own counts, never a sum", () => {
    const { html } = render(<Classes doc={DOC} error={null} />)
    const reg = text(card(html, 'inferencex'))
    const rec = text(card(html, 'inferencex-reconstructed'))
    expect(reg).toContain('199 scored of 20,000 points')
    expect(rec).toContain('213 scored of 213 points')
    expect(html).not.toContain('20,213') // 20,000 + 213: the page adds nothing across classes
  })

  it('tags the reconstructed and provisional classes, and marks an interim one', () => {
    const { html } = render(<Classes doc={DOC} error={null} />)
    const rec = text(card(html, 'inferencex-reconstructed'))
    expect(rec).toContain('Llama-3.3-70B points reconstructed recipe, G4') // the tag comes from the kind, not from the label
    expect(rec).toContain('interim')
    expect(text(card(html, 'configiq'))).toContain('provisional, G3 at best, outside the headline')
    expect(text(card(html, 'inferencex'))).not.toMatch(/reconstructed|provisional|interim/)
  })

  it('shows accuracy by grade with ITL only where the class has it, and "too few points" under the minimum', () => {
    const { html } = render(<Classes doc={DOC} error={null} />)
    const cq = text(card(html, 'configiq'))
    expect(cq).toContain('ITL error')
    expect(cq).toContain('20.7% · median −14.1% · 12 pts')
    expect(text(card(html, 'inferencex'))).not.toContain('ITL error')
    expect(text(card(html, 'inferencex'))).toContain('25.7% · 199 pts')
    expect(cq).toContain('too few points')
  })

  it('names the reconstructed class\'s substitutions and each class\'s refusals', () => {
    const { html } = render(<Classes doc={DOC} error={null} />)
    expect(text(card(html, 'inferencex-reconstructed'))).toContain('client_difference send_gap 213 closed loop')
    expect(text(card(html, 'inferencex'))).toContain('field_not_modelled moe_runner_backend 6')
    // every class's substitutions are collapsed by default (the reader expands them); the names stay in the markup
    expect(card(html, 'inferencex-reconstructed')).toMatch(/<details class="about"><summary>What differs from the run/)
    expect(card(html, 'configiq')).toMatch(/<details class="about"><summary>What differs from the run/)
  })

  it('shows anchor status and the provisional band as two separate facts, and never a withheld test split', () => {
    const html = render(<Classes doc={DOC} error={null} />).html
    const cq = text(card(html, 'configiq'))
    expect(cq).toContain('anchor source: every unit is an anchor unit')
    expect(cq).toContain('provisional, G3 at best, outside the headline')
    expect(cq).not.toContain('test split)')
    expect(text(card(html, 'inferencex'))).not.toContain('anchor source')
    expect(text(card(html, 'inferencex-reconstructed'))).not.toContain('anchor source')
  })

  it('shows the configiq card as rows, rows scored, partition and one plain line, with no TTFT figure and no refusal list', () => {
    const cq = text(card(render(<Classes doc={DOC} error={null} />).html, 'configiq'))
    expect(cq).toContain('12 scored of 30 rows in the dataset')
    expect(cq).toContain('Partition: anchor-only (D9): every row is an anchor row; none is withheld as a test split.')
    expect(cq).toContain('The remaining rows wait on dataset clarifications from the configiq team.')
    expect(cq).toContain("TTFT: first-token time awaits the team's definition.")
    expect(cq).not.toContain('TTFT error')
    expect(cq).not.toContain('refused, by name')
    expect(cq).not.toContain('Why points are not scored')
    expect(cq).toContain('m/gemma · model-side gap in our simulator 12 54.8% · median +3.0% · 12 pts')
  })

  it("says in the regular card that its SGLang points are not the SGLang card's", () => {
    const reg = text(card(render(<Classes doc={DOC} error={null} />).html, 'inferencex'))
    expect(reg).toContain('Not scored in this run; see the SGLang card, not added here.')
  })

  const DISCLAIMER = "development split, not the ledger's official held-out"
  const prospective = (regret: ClassEntry['regret']) =>
    entry({
      id: 'vllm-ci-perf',
      label: 'vllm-ci-perf, prospective rows',
      kind: 'prospective',
      disclaimer: DISCLAIMER,
      freeze: { date: '2026-11-19', basis: 'rows dated after sources.yaml revision.cutoff' },
      measured_dates: { first: '2026-11-20', last: '2026-12-09' },
      regret,
    })

  it('puts the disclaimer on every prospective card as a banner, with its freeze and its regret', () => {
    const many = {
      ...prospective({ value: 'output_tput_per_gpu', groups: 12, configs: 40, regret: 0.051, top1: 0.5, spearman: 0.8125 }),
      accuracy_by_grade: { G1: none, G2: none, G3: none, G4: { ttft: fig(40, 12.5), tpot: fig(40, 8.25), tput: fig(40, 6.5) } },
    }
    const { html, errors } = render(<Classes doc={{ ...DOC, classes: [DOC.classes[0]!, many] }} error={null} />)
    expect(errors).toEqual([])
    const c = text(card(html, 'vllm-ci-perf'))
    expect(card(html, 'vllm-ci-perf')).toContain('class="disclaimer-banner" role="note"')
    expect(c).toContain(DISCLAIMER)
    expect(c).toContain('prospective, development split')
    expect(c).toContain('Frozen 2026-11-19: points are rows dated after sources.yaml revision.cutoff; none is ever fit or selected on.')
    expect(c).toContain('Ranking regret 5.1% over 12 groups of 40 configurations; top-1 50.0%, Spearman 0.81.')
    expect(c).toContain("Ranked by output throughput per GPU: the benchmark's recorded figure against the simulated run's.")
    expect(c).toContain('Throughput error')
    expect(c).toContain('6.5%')
    expect(text(card(html, 'inferencex'))).not.toContain('Throughput error')
    expect(text(card(html, 'inferencex'))).not.toContain(DISCLAIMER)
    const few = text(card(render(<Classes doc={{ ...DOC, classes: [prospective({ groups: 2, regret: 'too few groups' })] }} error={null} />).html, 'vllm-ci-perf'))
    expect(few).toContain('Ranking regret: too few groups (2 with 3 or more configurations; 10 are needed).')
    const unranked = text(card(render(<Classes doc={{ ...DOC, classes: [prospective({ groups: 12, regret: 'too few groups' })] }} error={null} />).html, 'vllm-ci-perf'))
    expect(unranked).toContain('Ranking regret: none of the 12 groups with 3 or more configurations could be ranked.')
    const noSpearman = text(card(render(<Classes doc={{ ...DOC, classes: [prospective({ groups: 12, configs: 40, regret: 0.051, top1: 0.5, spearman: 'too few groups' })] }} error={null} />).html, 'vllm-ci-perf'))
    expect(noSpearman).toContain('top-1 50.0%, Spearman: too few groups.')
  })

  it('refuses a prospective class without its disclaimer', () => {
    const c = prospective({ groups: 0, regret: 'too few groups' }) as Partial<ClassEntry>
    delete c.disclaimer
    expect(() => validateClasses({ ...DOC, classes: [c] })).toThrow(/prospective class vllm-ci-perf lacks "disclaimer"/)
  })

  it('says so when the classes could not be loaded, and while loading', () => {
    expect(render(<Classes doc={null} error="classes.json answered 404" />).html).toContain('classes.json answered 404')
    expect(render(<Classes doc={null} error={null} />).html).toContain('Loading the classes')
  })
})

describe('the classes tab', () => {
  it('is reached by the route, shown without the summary, and does not change the other views', () => {
    expect(parseRoute('#/?view=classes').view).toBe('classes')
    expect(routeToHash({ ...parseRoute('#/'), view: 'classes' })).toBe('#/?view=classes')
    expect(parseRoute('#/?view=dev').view).toBe('dev')
    expect(parseRoute('#/').view).toBe('overview')
    const { html, errors } = render(<App summary={null} loadError={null} initialHash="#/?view=classes" classes={DOC} />)
    expect(errors).toEqual([])
    expect(html).toContain('Classes of points')
    expect(html).toMatch(/class="tab on"[^>]*>\s*Classes/)
  })
})

describe('the committed classes.json', () => {
  const raw = JSON.parse(readFileSync(fileURLToPath(new URL('../../data/latest/classes.json', import.meta.url)), 'utf8'))
  it('validates and renders, regular class first', () => {
    const doc = validateClasses(raw)
    expect(doc.classes[0]!.id).toBe('inferencex')
    const { html, errors } = render(<Classes doc={doc} error={null} />)
    expect(errors).toEqual([])
    expect(html).not.toMatch(/NaN|undefined/)
  })
  it('refuses a class of an unknown kind by that name, once every key is present', () => {
    const c = { ...DOC.classes[0]!, kind: 'mystery' }
    expect(() => validateClasses({ ...DOC, classes: [c] })).toThrow(/unknown kind "mystery"/)
  })
  it('is refused loudly when it is not a classes document', () => {
    expect(() => validateClasses({ format: 'classes-9', classes: [] })).toThrow(ClassesLoadError)
    expect(() => validateClasses({ format: 'classes-1', classes: [{ id: 'a', kind: 'mystery' }] })).toThrow(/lacks/)
  })
})


describe('fetching the classes', () => {
  it('happens only when the Classes tab is open, in a browser, and nothing is held yet', () => {
    expect(shouldFetchClasses('classes', null, null, true)).toBe(true)
    expect(shouldFetchClasses('overview', null, null, true)).toBe(false)
    expect(shouldFetchClasses('dev', null, null, true)).toBe(false)
    expect(shouldFetchClasses('classes', DOC, null, true)).toBe(false)
    // The Sources tab reads classes.json too, for InferenceX's coverage by GPU and engine.
    expect(shouldFetchClasses('sources', null, null, true)).toBe(true)
    expect(shouldFetchClasses('sources', DOC, null, true)).toBe(false)
    expect(shouldFetchClasses('sources', null, 'failed', true)).toBe(false)
    expect(shouldFetchClasses('sources', null, null, false)).toBe(false)
    expect(shouldFetchClasses('classes', null, 'failed', true)).toBe(false) // a failure is shown, not retried in a loop
    expect(shouldFetchClasses('classes', null, null, false)).toBe(false)
  })

  const answer = (status: number, body: unknown) =>
    (async () => new Response(JSON.stringify(body), { status })) as unknown as typeof fetch

  it('returns the validated document', async () => {
    expect((await fetchClasses(answer(200, DOC))).classes).toHaveLength(3)
  })
  it('reports a 404 with its status and says the classes are not published', async () => {
    await expect(fetchClasses(answer(404, {}))).rejects.toThrow(/answered 404.*not published/)
  })
  it('reports a file that is not a classes document', async () => {
    await expect(fetchClasses(answer(200, { format: 'x' }))).rejects.toThrow(ClassesLoadError)
  })
})

describe('a card\'s headline figure (v0.4.2 cards)', () => {
  const fig = (n: number, mape: number | 'too few points', signed_median: number | null = null) => ({ n, mape, signed_median })
  const cls = (acc: ClassEntry['accuracy_by_grade']): ClassEntry => ({ ...DOC.classes[0]!, accuracy_by_grade: acc })

  it('is the one grade\'s figure, median included, when one grade holds every graded point', () => {
    expect(headlineOf(cls({ G4: { tpot: fig(213, 15.1, 5.5) } }), 'tpot')).toEqual({ mape: 15.1, median: 5.5, n: 213, byGrade: false })
  })

  it('is the point-weighted MAPE, with no median, over several grades that each have a number', () => {
    const h = headlineOf(cls({ G2: { tpot: fig(10, 10, 1) }, G4: { tpot: fig(30, 20, 2) } }), 'tpot')
    expect(h.mape).toBeCloseTo((10 * 10 + 30 * 20) / 40, 9)
    expect(h).toMatchObject({ median: null, n: 40, byGrade: false })
  })

  it('is "by grade", never a guess, when a grade holding points withholds its figure', () => {
    expect(headlineOf(cls({ G2: { tpot: fig(3, 'too few points') }, G4: { tpot: fig(30, 20) } }), 'tpot')).toEqual(
      { mape: null, median: null, n: 33, byGrade: true })
  })

  it('is empty for a statistic no graded point has', () => {
    expect(headlineOf(cls({ G4: { tpot: fig(0, 'too few points') } }), 'tpot')).toEqual({ mape: null, median: null, n: 0, byGrade: false })
  })

  it('shows each class as a card in a grid, its figures on the face and the rest under "About this class"', () => {
    const { html } = render(<Classes doc={DOC} error={null} />)
    expect(html).toContain('class="cls-grid"')
    for (const c of DOC.classes) {
      const k = card(html, c.id)
      expect(k).toContain('<details class="cls-about"><summary>About this class</summary>')
      // the class's note is under About, not on the face
      expect(k.indexOf(c.note.slice(0, 40).replace(/'/g, '&#x27;'))).toBeGreaterThan(k.indexOf('About this class'))
    }
    expect(card(html, 'inferencex')).toContain('class="pill classtag kind-regular">regular</span>')   // the tag, not the label
  })
})

describe('a card\'s face: what it shows before "About this class"', () => {
  /** The card's markup before its About panel, as a reader sees it with About collapsed. */
  const face = (html: string, id: string) => { const k = card(html, id); return k.slice(0, k.indexOf('<details class="cls-about">')) }
  /** Each lead figure as [big figure, its label line], in order. */
  const leads = (f: string) =>
    [...f.matchAll(/<div class="cls-fig"><div class="cls-big">([\s\S]*?)<\/div><div class="cls-small">([\s\S]*?)<\/div><\/div>/g)]
      .map((m) => [text(m[1]!).trim(), text(m[2]!).trim()])
  const html = () => render(<Classes doc={DOC} error={null} />).html

  it('shows what each class scored, then each statistic\'s own figure with its own label, TPOT first, medians where published', () => {
    expect(leads(face(html(), 'inferencex-reconstructed'))).toEqual([
      ['213', 'scored of 213 points'],
      ['15.1%', 'TPOT MAPE · median +1.5%'],
      ['22.3%', 'TTFT MAPE · median −3.2%'],
    ])
    expect(leads(face(html(), 'inferencex'))).toEqual([
      ['199', 'scored of 20,000 points'],
      ['24.0%', 'TPOT MAPE'],                       // the regular class publishes no median
      ['25.7%', 'TTFT MAPE'],
    ])
    expect(leads(face(html(), 'configiq'))).toEqual([
      ['12', 'scored of 30 rows in the dataset'],
      ['21.8%', 'TPOT MAPE · median +1.0%'],
      ['20.7%', 'ITL MAPE · median −14.1%'],
    ])
  })

  it('reads "by grade", explained, where a grade holding points withholds its figure', () => {
    const doc = JSON.parse(JSON.stringify(DOC)) as ClassesDoc
    const rec = doc.classes.find((c) => c.id === 'inferencex-reconstructed')!
    rec.accuracy_by_grade.G3 = { tpot: { n: 4, mape: 'too few points', signed_median: 'too few points' }, ttft: { n: 4, mape: 'too few points', signed_median: 'too few points' } }
    const f = face(render(<Classes doc={doc} error={null} />).html, 'inferencex-reconstructed')
    expect(leads(f).slice(1).map((x) => x[0])).toEqual(['by grade', 'by grade'])
    expect(f).toContain('aria-label="Why by grade"')
  })

  it('keeps configiq\'s figure note and its MAPE by model, with a model\'s gap, on the face', () => {
    const f = text(face(html(), 'configiq'))
    expect(f).toContain("TTFT: first-token time awaits the team's definition.")
    expect(f).toContain('m/gemma · model-side gap in our simulator 12 54.8% 56.8%')
    expect(f).toContain('m/a 9 too few points too few points')
  })

  it('gives "provisional" its reason in a tooltip on the face: the inferred launch, not the grade', () => {
    const f = face(html(), 'configiq')
    expect(f).toContain('aria-label="Why provisional"')
    // the tooltip's text (rendered when it opens): the reason is the inferred launch, not the grade
    expect(PROVISIONAL_WHY).toContain('record the tensor parallelism and some engine settings, but not the launcher')
    expect(PROVISIONAL_WHY).toContain('It is the inferred launch, not the grade, that keeps them out')
    expect(PROVISIONAL_WHY).toContain('InferenceX points, G4 included, have their launch recorded')
    expect(PROVISIONAL_WHY).not.toContain('records its launch')
    expect(text(f)).toContain('provisional, G3 at best, outside the headline')
  })

  it('keeps the snapshot out of the page header, in the closing line', () => {
    const h = html()
    const head = h.slice(0, h.indexOf('class="cls-grid"'))
    expect(head).not.toContain('snap')
    expect(text(h.slice(h.indexOf('class="cls-grid"')))).toContain('Snapshot snap, built')
  })
})
