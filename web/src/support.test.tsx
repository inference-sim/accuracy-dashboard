/**
 * The support levels beside the headline (support.json, levels.py). The fixture is written by orchestrator/steward/test_levels.py
 * (test_the_web_fixture_is_what_levels_py_writes), so producer and consumer cannot drift.
 */
import { describe, expect, it } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { Support } from './components/Support'
import { fetchSupport, shouldFetchSupport, SupportLoadError, validateSupport } from './support'
import type { Summary } from './types'

const read = (name: string) => JSON.parse(readFileSync(fileURLToPath(new URL(`../testdata/${name}`, import.meta.url)), 'utf8'))
const DOC = validateSupport(read('support-1.fixture.json'))
const text = (h: string) => h.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')

describe('the support levels', () => {
  it('shows each chip and engine with its level, judged release and evidence, and a stewarded band with its interval', () => {
    const rows = [...renderToStaticMarkup(<Support doc={DOC} error={null} />).matchAll(/<tr title[^>]*>(.*?)<\/tr>/g)].map((m) => text(m[1]!))
    expect(rows).toHaveLength(DOC.levels.length)
    const npu = rows.find((r) => r.includes('example-npu'))!
    expect(npu).toContain('steward-checked')
    expect(npu).toContain(DOC.release.tag)
    expect(npu).toMatch(/TTFT 5\.5% \(95% 5\.2% to 5\.7%\)/)
    const h100 = rows.find((r) => r.includes('h100'))!
    expect(h100).toContain('validated')
    expect(h100).not.toContain('TTFT')
  })

  it('is beside the headline in Details, and the headline does not change with it', () => {
    const summary = read('render-fixture.v8.summary.json') as Summary
    const without = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?view=details" />)
    const withIt = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?view=details" support={DOC} />)
    expect(withIt).toContain('Support level by chip')
    expect(withIt.replace(/<section aria-label="Support levels">.*?<\/section>/, '')).toBe(without)
  })

  it('refuses another format and is fetched once, on Details only', async () => {
    expect(() => validateSupport({ ...DOC, format: 2 })).toThrow(SupportLoadError)
    expect(shouldFetchSupport('details', null, null, true)).toBe(true)
    expect(shouldFetchSupport('overview', null, null, true)).toBe(false)
    expect(shouldFetchSupport('details', DOC, null, true)).toBe(false)
    const missing = (async () => new Response('', { status: 404 })) as unknown as typeof fetch
    expect(await fetchSupport(missing)).toBeNull()
  })
})
