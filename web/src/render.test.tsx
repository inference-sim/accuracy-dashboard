/**
 * Headless render tests (vitest + renderToStaticMarkup, environment: 'node') — the stand-in
 * for "npm run dev and look". They assert the real snapshot renders with ZERO console errors
 * and no NaN/blank cells (RFC B1), and that the deep-link / tier / filter logic behaves.
 */
import { describe, expect, it, vi } from 'vitest'
import { renderToStaticMarkup } from 'react-dom/server'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { App } from './App'
import { validateSummary } from './load'
import { flattenPoints, aggregatePair } from './aggregate'
import type { Summary } from './types'

function loadFixture(): Summary {
  // A real signedprobe-derived snapshot, committed as a labeled test fixture. The SHIPPED
  // data/latest/summary.json is only ever CI-produced (RFC D2); this is not that file.
  const path = fileURLToPath(new URL('../testdata/render-fixture.summary.json', import.meta.url))
  return validateSummary(JSON.parse(readFileSync(path, 'utf8')))
}

describe('App renders the real CI-shaped snapshot', () => {
  it('renders with zero console errors and no NaN/undefined in the DOM', () => {
    const errors: string[] = []
    const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
      errors.push(a.map(String).join(' '))
    })
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    spy.mockRestore()
    expect(errors.join('\n')).toBe('')
    expect(html).not.toContain('NaN')
    expect(html).not.toContain('undefined')
    expect(html).not.toContain('>null<')
  })

  it('renders a selected topology points table with zero console errors (React-key safety)', () => {
    // The points table keys rows by `${concurrency}-${i}`, not concurrency alone, so it is safe
    // even if a topology ever carries repeat measurements at one concurrency (same deployment
    // measured twice). The latest-N filter + precision-separated topology grouping mean the
    // current fixture has one row per concurrency, but the key safety must still hold. Select the
    // first real topology and assert no console errors (incl. no "two children with same key").
    const summary = loadFixture()
    let sweepKey = ''
    outer: for (const m of summary.matrix)
      for (const w of m.rows)
        for (const g of w.rows)
          for (const t of g.rows) {
            sweepKey = `${m.model}|${w.label}|${g.label}|${t.label}`
            break outer
          }
    expect(sweepKey).not.toBe('') // the fixture has at least one topology
    const errors: string[] = []
    const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
      errors.push(a.map(String).join(' '))
    })
    renderToStaticMarkup(
      <App summary={summary} loadError={null} initialHash={`#/?sel=${encodeURIComponent(sweepKey)}&tier=all`} />,
    )
    spy.mockRestore()
    expect(errors.join('\n')).toBe('') // no "two children with the same key" warning
  })

  it('leads with the title and the two headline numbers, computed from every visible point (#23)', () => {
    const summary = loadFixture()
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={summary} loadError={null} />)
    expect(html).toContain('BLIS Accuracy')
    // The headline cards carry the overall TTFT and TPOT error, over the tier actually shown.
    const t = aggregatePair(flattenPoints(summary)).all.mape
    const pct = (v: number) => `${v.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`
    const stats = html.slice(html.indexOf('class="stats"'), html.indexOf('class="context"'))
    expect(stats).toContain(pct(t.ttft as number))
    expect(stats).toContain(pct(t.tpot as number))
    expect(html).toContain('lower is better')
    // ...and it appears once, as the headline, not again as a table row.
    expect(html).not.toContain('ALL MODELS')
  })

  it('the figure toggle is hidden with no banner when the run has no blis estimate figure at all (real fixture, unmodified)', () => {
    // render-fixture.summary.json is real signedprobe-derived data (its own comment at the top
    // of this file) and carries no blis estimate figures at all -- no nightly has ever run one
    // yet. That must render as "no toggle, no banner", never an empty "fast estimate" table.
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    expect(html).not.toContain('fast estimate')
    expect(html).not.toContain('disclaimer-banner')
    expect(html).not.toContain('confirm-banner')
  })

  /** A copy of the real fixture with a synthetic (test-only, never committed) estimate figure on
   *  every point, so the toggle has something to swap to. Never written back to the fixture
   *  file: that file stays real signedprobe-derived data, as documented above. */
  function withSyntheticEstimate(summary: Summary): Summary {
    const clone: Summary = JSON.parse(JSON.stringify(summary))
    for (const m of clone.matrix) for (const w of m.rows) for (const g of w.rows) for (const t of g.rows)
      for (const p of t.rows) {
        if (p.predicted?.ttft_ms == null || p.predicted?.tpot_ms == null) continue
        const estTtft = p.predicted.ttft_ms * 1.07
        const estTpot = p.predicted.tpot_ms * 0.94
        p.estimate = { ttft_ms: estTtft, tpot_ms: estTpot }
        const meas = p.measured
        p.estimate_error_pct = {
          ttft: meas?.ttft_ms ? (estTtft / meas.ttft_ms - 1) * 100 : null,
          tpot: meas?.tpot_ms ? (estTpot / meas.tpot_ms - 1) * 100 : null,
        }
      }
    return clone
  }

  it('the estimate toggle swaps the shown figures, leaves the headline alone, and shows the banner', () => {
    const errors: string[] = []
    const spy = vi.spyOn(console, 'error').mockImplementation((...a) => {
      errors.push(a.map(String).join(' '))
    })
    const summary = withSyntheticEstimate(loadFixture())
    const runHtml = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?tier=all" />)
    const estimateHtml = renderToStaticMarkup(
      <App summary={summary} loadError={null} initialHash="#/?tier=all&mode=estimate" />,
    )
    spy.mockRestore()
    expect(errors.join('\n')).toBe('')
    // The headline (computed over DEFAULT_ROUTE, never the active mode) is byte-identical either way.
    const headlineOf = (html: string) => html.slice(html.indexOf('class="stats"'), html.indexOf('class="context"'))
    expect(headlineOf(estimateHtml)).toBe(headlineOf(runHtml))
    // Each view shows exactly one banner, naming its own mode: full run gets the green confirm
    // banner, estimate gets the warn disclaimer banner, never both and never the other's.
    expect(runHtml).toContain('confirm-banner')
    expect(runHtml).not.toContain('disclaimer-banner')
    expect(estimateHtml).toContain('disclaimer-banner')
    expect(estimateHtml).not.toContain('confirm-banner')
    expect(estimateHtml).toContain('blis estimate')
    const tableOf = (html: string) => html.slice(html.indexOf('Accuracy by model'))
    expect(tableOf(estimateHtml)).not.toBe(tableOf(runHtml))
  })

  it('renders every model when the populated tier is viewed (via deep-link)', () => {
    // The direct path leaves settings resolved, so every point lands in the "all" tier (zero in
    // measured·resolved). Every model must still render. Drive to the "all" tier via deep-link.
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} initialHash="#/?tier=all" />)
    expect(html).toContain('deepseek-v4-pro')
    expect(html).toContain('gpt-oss-120b')
    expect(html).toContain('kimi-k2.5')
    expect(html).toContain('minimax-m2.5')
  })

  it('a grade with no points says so, and the control stays on the grade asked', () => {
    // The direct-path fixture has no G1 point (v1 points are read as G1 only when measured·resolved).
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} initialHash="#/?grade=G1" />)
    expect(html).toContain('no points at this grade yet')
    expect(html).toContain('<span class="clk on">G1</span>')
    expect(html).toContain('<span class="clk ">all graded</span>')
  })

  it('an old ?tier=measured_or_resolved link opens on G1', () => {
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} initialHash="#/?tier=measured_or_resolved" />)
    expect(html).toContain('<span class="clk on">G1</span>')
  })

  it('opens on all graded points by default, with the cumulative grades beside it', () => {
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    expect(html).toContain('<span class="clk on">all graded</span>')
    for (const label of ['G1', 'up to G2', 'up to G3']) expect(html).toContain(`>${label}</span>`)
    expect(html).not.toContain('measured·resolved')
  })

  it('speaks to an outside reader: no internal terms, no disabled controls (#23)', () => {
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    for (const internal of ['blis replay', 'BLIS vs InferenceX', 'disabled in v0.1.0', ' wl ·', ' topo<']) {
      expect(html).not.toContain(internal)
    }
    // model rows carry no facet: the expanded rows already show GPUs and workloads
    expect(html).not.toMatch(/\d+ GPUs? · \d+ workloads? · \d+ deployments?/)
  })

  it('a deep-linked selected topology populates the points table with measured vs predicted', () => {
    const summary = loadFixture()
    // first topology sweepKey from the fixture
    const m = summary.matrix[0]!
    const w = m.rows[0]!
    const g = w.rows[0]!
    const t = g.rows[0]!
    const sweepKey = `${m.model}|${w.label}|${g.label}|${t.label}`
    const hash = `#/?sel=${encodeURIComponent(sweepKey)}&tier=all`
    const html = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash={hash} />)
    expect(html).toContain('Points — ')
    expect(html).toContain(m.model)
    // the points table header
    expect(html).toContain('meas')
    expect(html).toContain('pred')
  })

  it('shows the provenance rail from the summary (not hardcoded)', () => {
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    expect(html).toContain('v0.10.0') // resolved BLIS release
    expect(html).toContain('0.2.1') // catalog
    expect(html).toContain('v0.1.1') // registry
    expect(html).toContain('2026-09-28') // dump tag
  })

  it('shows the future-metrics note and run-wide counts', () => {
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} />)
    expect(html).toContain('tail-latency and throughput accuracy are planned for a future release')
    expect(html).toContain('points scored')
    expect(html).toContain('not scored')
    expect(html).toContain('multi-node')
  })

  it('renders a clear error (not a blank page) when loading fails', () => {
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={null} loadError={'fetching data/latest/summary.json returned HTTP 404'} />)
    expect(html).toContain('Could not load this snapshot')
    expect(html).toContain('HTTP 404')
  })

  it('renders the nightly run-picker when an index with >1 run is supplied', () => {
    const index = {
      schema_version: 1 as const,
      latest: 'b',
      retention_days: 30,
      runs: [
        { snapshot_id: 'b', generated_at: null, blis_release: 'v0.10.0', ix_release: 'db-dump/2026-09-28', path: 'snapshots/b/summary.json' },
        { snapshot_id: 'a', generated_at: null, blis_release: 'v0.10.0', ix_release: 'db-dump/2026-09-21', path: 'snapshots/a/summary.json' },
      ],
    }
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} index={index} initialHash="#/?view=dev" />)
    expect(html).toContain('Nightly run')
    expect(html).toContain('does not re-run')
    // the picker is the styled dropdown (native <select> replaced per jgchn review); it shows the
    // latest run's label and is interactive (not disabled) when >1 run exists
    expect(html).toContain('dd-trigger box runsel')
    expect(html).toContain('aria-label="Select the nightly run (A)"')
    expect(html).not.toContain('aria-label="Select the nightly run (A)" disabled')
  })

  it('tags an API-ingest run · API in the picker, per #15', () => {
    // The picker trigger shows the selected (latest) run's label; its ingest tag is · API.
    const index = {
      schema_version: 1 as const,
      latest: 'api1',
      keep_api: 5,
      runs: [
        { snapshot_id: '2026-10-23_blis-v0.12.0_ix-api', generated_at: null, blis_release: 'v0.12.0', ix_release: 'api-2026-10-23', ingest: 'api' as const, path: 'snapshots/api1/summary.json' },
        { snapshot_id: '2026-10-21_blis-v0.11.0_ix-api', generated_at: null, blis_release: 'v0.11.0', ix_release: 'api-2026-10-23', ingest: 'api' as const, path: 'snapshots/api2/summary.json' },
      ],
    }
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} index={index} initialHash="#/?view=dev" />)
    expect(html).toContain('v0.12.0 · API · latest')
  })

  it('tags a legacy dump run · dump, and treats a missing ingest field as dump', () => {
    const index = {
      schema_version: 1 as const,
      latest: 'a',
      runs: [
        // No ingest field: an index published before the field existed → a dump run.
        { snapshot_id: '2026-09-28_blis-v0.12.0', generated_at: null, blis_release: 'v0.12.0', ix_release: 'db-dump/2026-09-28', path: 'snapshots/a/summary.json' },
      ],
    }
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} index={index} initialHash="#/?view=dev" />)
    expect(html).toContain('v0.12.0 · dump')
  })

  it('keeps the run-picker off the visitor Overview, even with an index (#23)', () => {
    const index = { schema_version: 1 as const, latest: 'a', retention_days: 30, runs: [{ snapshot_id: 'a', generated_at: null, blis_release: 'v0.10.0', ix_release: 'db-dump/2026-09-28', path: 'snapshots/a/summary.json' }] }
    expect(renderToStaticMarkup(<App initialHash="#/?view=details" summary={loadFixture()} loadError={null} index={index} />)).not.toContain('Nightly run')
  })

  it('omits the run-picker entirely when there is no index', () => {
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} index={null} initialHash="#/?view=dev" />)
    expect(html).not.toContain('Nightly run')
  })

  it('shows the run-picker (disabled, no "re-run" note) for a single-run index', () => {
    const index = {
      schema_version: 1 as const,
      latest: 'a',
      retention_days: 30,
      runs: [{ snapshot_id: 'a', generated_at: null, blis_release: 'v0.10.0', ix_release: 'db-dump/2026-09-28', path: 'snapshots/a/summary.json' }],
    }
    const html = renderToStaticMarkup(<App summary={loadFixture()} loadError={null} index={index} initialHash="#/?view=dev" />)
    expect(html).toContain('Nightly run') // picker shown as provenance
    expect(html).toContain('disabled') // but not interactive with only one run
    expect(html).not.toContain('does not re-run') // note only when there are older runs
  })
})

describe('the vLLM version is shown, never filtered on', () => {
  it('has no version filter, and an old vllm= link shows every point', () => {
    const summary = loadFixture()
    const base = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?tier=all" />)
    expect(base).not.toContain('Filter by vLLM version')
    const old = renderToStaticMarkup(<App summary={summary} loadError={null} initialHash="#/?tier=all&vllm=v%3A0.29.0" />)
    expect(old).toBe(base)
  })

  it('shows the error direction with an arrow, not a good/bad colour (PR #26 review)', () => {
    const summary = loadFixture()
    const mm = summary.matrix[0]!, w = mm.rows[0]!, g = w.rows[0]!, t = g.rows[0]!
    const sweepKey = `${mm.model}|${w.label}|${g.label}|${t.label}`
    const html = renderToStaticMarkup(
      <App summary={summary} loadError={null} initialHash={`#/?sel=${encodeURIComponent(sweepKey)}&tier=all`} />,
    )
    const pts = html.slice(html.indexOf('readout pts'))
    expect(pts).not.toMatch(/err-(pos|neg)/)
    expect(pts).toMatch(/err-dir[^>]*>[▲▼]</)
    expect(pts).toContain('BLIS predicted higher than measured')
  })

  it('links the commit (and a release tag) and leaves the catalog, kernel and registry as text', () => {
    const summary = loadFixture()
    const html = renderToStaticMarkup(<App initialHash="#/?view=details" summary={summary} loadError={null} />)
    const b = summary.provenance!.blis!
    const rail = html.slice(html.indexOf('class="about-prov"'))
    expect(rail).toContain(b.release)
    expect(rail).toContain(`${b.commit_sha.slice(0, 7)}…`)
    expect(rail).toContain(`href="https://github.com/inference-sim/inference-sim/commit/${b.commit_sha}"`)
    if (/^v\d/.test(b.release)) expect(rail).toContain(`href="https://github.com/inference-sim/inference-sim/releases/tag/${b.release}"`)
    expect(rail).not.toMatch(/href="https:\/\/github\.com\/inference-sim\/blis-/)
  })

  it('totals recompute from visible points (not the stored node metrics)', () => {
    const summary = loadFixture()
    const all = flattenPoints(summary)
    const half = all.slice(0, Math.floor(all.length / 2))
    const full = aggregatePair(all)
    const partial = aggregatePair(half)
    // A different subset generally yields a different mean — proving it's recomputed, not stored.
    expect(partial.all.mape.n).toBeLessThan(full.all.mape.n)
  })
})
