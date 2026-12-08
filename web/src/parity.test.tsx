/**
 * The parity section: estimate against run, by regime. It reads what a visitor reads (the page's text), from the published table,
 * and states no measured value.
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { validateSummary } from './load'
import { fetchParity, ParityLoadError, ParityNotPublished, validateParity } from './parity'

const raw = (name: string): any => JSON.parse(readFileSync(fileURLToPath(new URL(`../testdata/${name}`, import.meta.url)), 'utf8'))
const summary = () => validateSummary(raw('render-fixture.v5.decisions.summary.json'))
const doc = () => validateParity(raw('parity.v1.json'))

function text(parity: ReturnType<typeof doc> | null): { text: string; errors: string[] } {
  const errors: string[] = []
  const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
    errors.push(a.map(String).join(' '))
  })
  const html = renderToStaticMarkup(<App summary={summary()} loadError={null} initialHash="#/" parity={parity} />)
  spy.mockRestore()
  const i = html.indexOf('Estimate against run</h2>')
  const t = i < 0 ? '' : html.slice(i, html.indexOf('</section>', i)).replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ')
  return { text: t, errors }
}

describe('parity section', () => {
  it('shows the release, the counts and a row per regime for the level and the difference', () => {
    const { text: t, errors } = text(doc())
    expect(errors).toEqual([])
    expect(t).toContain('release v0.23.0')
    expect(t).toContain('3 of 4 points answered')
    expect(t).toContain('1 refused')
    expect(t).toContain('Level error')
    expect(t).toContain('Difference error')
    expect(t).toContain('one vllm instance under a closed loop of N clients')
    expect(t).toContain('all regimes')
    expect(t).toContain('No measured value enters this table')
  })

  it('is absent when no table is published', () => {
    expect(text(null).text).toBe('')
  })
})

describe('parity loading', () => {
  const ok = (body: unknown) => ({ ok: true, json: async () => body }) as Response
  it('reads the newest release of the index', async () => {
    const seen: string[] = []
    const fetcher = (async (url: string) => {
      seen.push(url)
      return url.endsWith('index.json')
        ? ok({ format: 'parity-index-1', releases: [{ release: 'v0.22.0', json: 'parity-v0.22.0.json' }, { release: 'v0.23.0', json: 'parity-v0.23.0.json' }] })
        : ok(raw('parity.v1.json'))
    }) as unknown as typeof fetch
    const d = await fetchParity(fetcher, 'data/parity/index.json')
    expect(d.release).toBe('v0.23.0')
    expect(seen).toEqual(['data/parity/index.json', 'data/parity/parity-v0.23.0.json'])
  })
  it('says not published for a 404 or a page that is not JSON', async () => {
    await expect(fetchParity((async () => ({ ok: false, status: 404 })) as unknown as typeof fetch)).rejects.toBeInstanceOf(ParityNotPublished)
    await expect(fetchParity((async () => ({ ok: true, json: async () => { throw new Error('html') } })) as unknown as typeof fetch)).rejects.toBeInstanceOf(ParityNotPublished)
  })
  it('refuses a malformed table loudly', () => {
    const bad = raw('parity.v1.json')
    bad.level[0].median = 'x'
    expect(() => validateParity(bad)).toThrow(ParityLoadError)
    expect(() => validateParity({ ...raw('parity.v1.json'), format: 'parity-2' })).toThrow(ParityLoadError)
  })
})
