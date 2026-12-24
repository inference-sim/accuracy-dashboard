// Browser smoke-test (RFC B1): load the site in headless Chromium and fail on ANY console error
// / page error / failed request. Stronger than renderToStaticMarkup because it exercises the real
// fetch + client reconciliation path — which is the ONLY place React surfaces warnings like
// duplicate keys (SSR does not emit them), the class of bug that repeat-concurrency points caused.
//
// Two modes:
//   - default: serve ./dist (expects `vite build` + dist/data/latest/summary.json). Production
//     React strips warnings, so this catches runtime throws / failed fetches / NaN, not warnings.
//   - SMOKE_URL=<url>: target an already-running server (e.g. `npm run dev` at :5173). Against the
//     DEV server React is unminified and emits key/validation warnings — run this in CI too.
import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { extname, join, normalize } from 'node:path'
import { chromium } from 'playwright'

const EXTERNAL = process.env.SMOKE_URL || ''
const ROOT = normalize(join(process.cwd(), 'dist'))
const PORT = 4873
const BASE = EXTERNAL || `http://localhost:${PORT}`
const MIME = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.svg': 'image/svg+xml',
}

const server = EXTERNAL
  ? null
  : createServer(async (req, res) => {
      try {
        let p = decodeURIComponent((req.url || '/').split('?')[0])
        if (p === '/') p = '/index.html'
        const full = normalize(join(ROOT, p))
        if (!full.startsWith(ROOT)) {
          res.writeHead(403).end('forbidden')
          return
        }
        await stat(full)
        const body = await readFile(full)
        res.writeHead(200, { 'content-type': MIME[extname(full)] || 'application/octet-stream' })
        res.end(body)
      } catch {
        res.writeHead(404).end('not found')
      }
    })

if (server) await new Promise((r) => server.listen(PORT, r))

const browser = await chromium.launch()
const page = await browser.newPage()
const problems = []
// data/index.json is OPTIONAL by design: loadIndex() tolerates its absence (a site published
// before the run-picker existed) and degrades to latest-only. A 404 on it is expected, not a
// defect. The browser's generic "Failed to load resource: 404" console message does NOT carry
// the URL, so we can't filter by text — instead we track which URLs actually 4xx'd via the
// `response` event, and treat a bare 404 console error as noise IFF the only 4xx responses were
// the optional index (or overview.json, below). Any other 4xx (or any non-404 console error) is fatal.
const bad4xx = [] // non-index URLs that returned >=400
const consoleErrors = [] // collected, judged at the end (avoids a console/response ordering race)
// data/latest/overview.json is optional the same way: a site without it opens Details with a notice (#252), which the Overview
// check below accepts; the fallback is also forced further down, so it stays covered when the staged data has the file.
// data/latest/support.json is optional too: a site that publishes no support levels shows no section.
const isOptionalIndex = (u) => /(index|overview|support)\.json(\?|$)/.test(u)
page.on('response', (r) => {
  if (r.status() >= 400 && !isOptionalIndex(r.url())) bad4xx.push(`${r.status()} ${r.url()}`)
})
page.on('console', (m) => {
  if (m.type() === 'error') consoleErrors.push(m.text())
})
page.on('pageerror', (e) => problems.push(`pageerror: ${e.message}`))
page.on('requestfailed', (r) => {
  if (!isOptionalIndex(r.url())) problems.push(`requestfailed: ${r.url()} ${r.failure()?.errorText}`)
})

let ok = true
try {
  // The Overview (#242) is the default page and reads overview.json. A site without that file opens Details instead, with a
  // notice (#252): the page must then be Details with its tables, not an Overview with nothing on it.
  await page.goto(`${BASE}/#/`, { waitUntil: 'networkidle', timeout: 30000 })
  await page.waitForSelector('.ov h1, .ov-fallback, .viewerror', { timeout: 15000 }).catch(() => {})
  if (await page.$('.viewerror')) problems.push('the Overview failed to load overview.json (not a missing file: an invalid one)')
  else if (await page.$('.ov-fallback')) {
    if (!page.url().includes('view=details')) problems.push(`the not-published fallback left the address at ${page.url()}, not Details`)
    if (!(await page.waitForSelector('table.readout', { timeout: 15000 }).catch(() => null))) problems.push('the not-published fallback opened Details, but Details drew no table')
  } else if (!(await page.$('.ov h1'))) problems.push('the Overview rendered neither its page nor the Details fallback')
  else if (await page.$('.ov h1')) {
    const ovText = await page.textContent('.ov')
    for (const bad of ['NaN', 'undefined', 'Infinity']) if (ovText && ovText.includes(bad)) problems.push(`the Overview contains "${bad}"`)
    if (!(await page.$('.ov svg.ov-chart circle'))) problems.push('the Overview drew no point in its charts')
  }
  // The #252 fallback, whatever the staged data holds: with overview.json answering 404, `#/` must open Details with its notice
  // and tables, and a click on the Overview tab from another tab must stay on the Overview and explain itself. Forced here, so
  // the fallback stays covered once the committed data (or the night) carries the file.
  const fb = await browser.newPage()
  fb.on('pageerror', (e) => problems.push(`pageerror (no overview.json): ${e.message}`))
  await fb.route('**/data/latest/overview.json', (r) => r.fulfill({ status: 404, body: 'not found' }))
  await fb.goto(`${BASE}/#/`, { waitUntil: 'networkidle', timeout: 30000 })
  if (!(await fb.waitForSelector('.ov-fallback', { timeout: 15000 }).catch(() => null))) problems.push('without overview.json, #/ did not open Details with its notice')
  else {
    if (!fb.url().includes('view=details')) problems.push(`without overview.json, the address stayed at ${fb.url()}, not Details`)
    if (!(await fb.waitForSelector('table.readout', { timeout: 15000 }).catch(() => null))) problems.push('without overview.json, Details drew no table')
  }
  await fb.close()
  const tab = await browser.newPage()
  tab.on('pageerror', (e) => problems.push(`pageerror (no overview.json, Overview tab): ${e.message}`))
  await tab.route('**/data/latest/overview.json', (r) => r.fulfill({ status: 404, body: 'not found' }))
  await tab.goto(`${BASE}/#/?view=classes`, { waitUntil: 'networkidle', timeout: 30000 })
  await tab.click('nav.tabs button.tab:has-text("Overview")')
  if (!(await tab.waitForSelector('.ov-missing', { timeout: 15000 }).catch(() => null))) problems.push('without overview.json, the Overview tab did not show its explanation')
  else if (tab.url().includes('view=details') || (await tab.$('.ov-fallback'))) problems.push('without overview.json, a click on the Overview tab moved the reader to Details')
  await tab.close()

  // The full tables moved to the Details tab.
  await page.goto(`${BASE}/#/?view=details`, { waitUntil: 'networkidle', timeout: 30000 })
  // The data load is async; wait for a real number cell to appear.
  await page.waitForSelector('table.readout', { timeout: 15000 })
  // Drill model → workload → GPU → topology so the POINTS table renders. FAIL LOUD if a level is
  // missing (PR #3 review T-c): the old `if (el)` silently skipped, so a broken table that renders
  // no rows would pass the smoke. Each level must exist for the real snapshot.
  for (const sel of ['tr.r0.selrow', 'tr.r1.selrow', 'tr.r2.selrow', 'tr.r3']) {
    const el = await page.$(sel)
    if (!el) {
      problems.push(`drill-down: expected a row matching "${sel}" but found none (table is empty or broken)`)
      break
    }
    // A topology row is selected by clicking it, but its name cell holds the provenance mark, whose click opens a tooltip
    // and must not select (SummaryTable stops it). Playwright clicks a row at its centre, which on the production snapshot
    // (every point carries the mark) is that mark, so click the row's last cell, a number a reader would click.
    if (sel === 'tr.r3') await (await el.$('td:last-child')).click()
    else await el.click()
    await page.waitForTimeout(300)
  }
  await page.waitForTimeout(300)
  // After drilling to a topology, the points table must actually render rows (not the empty prompt).
  const ptRows = await page.$$('table.pts tbody tr')
  if (ptRows.length === 0) {
    // Say what the page showed, so a failure on new data can be read from the log.
    const seen = await page.evaluate(() => ({
      hash: location.hash,
      topologyRows: document.querySelectorAll('tr.r3').length,
      rowClass: document.querySelector('tr.r3')?.className,
      selected: document.querySelectorAll('tr.selected, tr.r3.on').length,
      pointsArea: (document.querySelector('.pts-empty, .pts-hint')?.textContent || '').slice(0, 160),
    }))
    problems.push('drill-down: points table rendered zero rows after selecting a topology ' + JSON.stringify({ ...seen }))
  }

  // The vLLM version is shown per point, never filtered on: no version dropdown.
  if (await page.$('.dd-trigger.vllmsel')) problems.push('the removed vLLM version filter is back')

  // Exercise a term tooltip (accessible hover/focus popover): focus a term → role=tooltip appears,
  // Esc hides it. Covers the interactive a11y path SSR can't.
  const term = await page.$('.term')
  if (term) {
    await term.focus()
    await page.waitForSelector('[role="tooltip"]', { timeout: 2000 }).catch(() => {})
    if (!(await page.$('[role="tooltip"]'))) problems.push('term tooltip did not appear on focus')
    await page.keyboard.press('Escape')
    await page.waitForTimeout(100)
    if (await page.$('[role="tooltip"]')) problems.push('term tooltip did not hide on Esc')
    // Esc must not strand the keyboard: focus stays on the trigger, so a subsequent keydown has to
    // reopen it in place (jgchn review — the dismiss-latch re-arm path).
    await page.keyboard.press('ArrowDown')
    await page.waitForTimeout(100)
    if (!(await page.$('[role="tooltip"]'))) problems.push('term tooltip did not reopen on keydown after Esc')
  } else {
    problems.push('no .term tooltip trigger found on the page')
  }

  const text = await page.textContent('body')
  // Explicit markers, never NaN/blank/undefined leaking to the DOM (RFC B1).
  for (const bad of ['NaN', 'undefined', 'Infinity']) {
    if (text && text.includes(bad)) problems.push(`DOM contains "${bad}"`)
  }
  // The Overview's title and its headline numbers (#26 replaced the sidebar and .viewhead).
  const title = await page.textContent('h1.pagetitle').catch(() => null)
  if (!title || !title.includes('BLIS Accuracy')) problems.push('page title missing')
  if (!(await page.$('section.headline .stat-value'))) problems.push('headline missing')

  // Exercise the styled dropdown (replaces native <select>) on the developer page's run picker:
  // open it, assert the popup listbox appears, pick the last option, confirm it closes. This is
  // the interactive path SSR can't cover. The picker needs data/index.json, which is optional
  // (see above): without one there's no picker, and nothing to exercise.
  await page.goto(`${BASE}/#/?view=dev`, { waitUntil: 'networkidle', timeout: 30000 })
  await page.waitForSelector('.dd-trigger.runsel', { timeout: 5000 }).catch(() => {})
  const ddTrigger = await page.$('.dd-trigger.runsel')
  if (ddTrigger && (await ddTrigger.isEnabled())) {
    await ddTrigger.click()
    await page.waitForSelector('.dd-list [role="option"]', { timeout: 3000 })
    const opts = await page.$$('.dd-list .dd-opt')
    if (opts.length < 1) problems.push('dropdown opened with no options')
    await opts[opts.length - 1].click()
    await page.waitForTimeout(150)
    if (await page.$('.dd-list')) problems.push('dropdown did not close after selection')
  }

  // The classes page, when the served data holds classes.json (the nightly gate and CI stage it; a bare snapshot has none, and the
  // page then says so). Every class is one card, and no card shows NaN or undefined.
  const haveClasses = (await page.request.get(`${BASE}/data/latest/classes.json`)).ok()
  if (haveClasses) {
    await page.goto(`${BASE}/#/?view=classes`, { waitUntil: 'networkidle', timeout: 30000 })
    await page.waitForSelector('section.classcard', { timeout: 5000 }).catch(() => {})
    const cards = await page.$$('section.classcard')
    if (cards.length < 1) problems.push('classes page rendered no class card')
    const body = await page.innerText('.classes')
    if (/NaN|undefined/.test(body)) problems.push('classes page shows NaN or undefined')
  }

  // The decision-grades page with fronts: serve the version 5 test fixture as the latest summary (the committed data holds no
  // decision grades), then use the figure the way a reader does: the two panels (measured and BLIS; the fitted decision stage
  // is gone), a front button, the case dropdown, and a point reached from the keyboard whose title names its configuration.
  const fixture = await readFile(join(process.cwd(), 'testdata', 'render-fixture.v5.fronts.summary.json'), 'utf8')
  await page.route('**/data/latest/summary.json', (r) => r.fulfill({ status: 200, contentType: 'application/json', body: fixture }))
  await page.goto(`${BASE}/?decisions-fixture#/?view=details`, { waitUntil: 'networkidle', timeout: 30000 })
  await page.waitForSelector('.dec-panels figure', { timeout: 10000 }).catch(() => {})
  if ((await page.$$('.dec-panels figure')).length !== 2) problems.push('decision figure: expected two panels (measured, BLIS)')
  await page.click('.dec-fbtn:text-is("XT")')
  const label = await page.getAttribute('.dec-panels svg', 'aria-label')
  if (!label || !label.includes('XT front')) problems.push(`decision figure: choosing XT did not redraw the figure (${label})`)
  await page.click('.dec-controls .dd-trigger')
  const options = await page.$$('.dd-list .dd-opt')
  if (options.length !== 2) problems.push(`decision figure: expected two cases in the dropdown, found ${options.length}`)
  else await options[1].click()
  await page.waitForTimeout(150)
  if ((await page.$$('.dec-panels figure')).length !== 2) problems.push('decision figure: every case draws two panels (measured, BLIS)')
  const mark = await page.$('.dec-panels .dec-mark')
  if (!mark) problems.push('decision figure: no point drawn')
  else {
    await mark.focus()
    const title = await mark.$eval('title', (t) => t.textContent)
    if (!title || !/concurrency \d+/.test(title) || !/tp\d|PD\[/.test(title)) problems.push(`decision figure: a point's title does not name its configuration (${title})`)
    if (!(await page.evaluate(() => document.activeElement?.classList.contains('dec-mark')))) problems.push('decision figure: a point cannot take keyboard focus')
    // The readout shows the focused point, the focus ring is a drawn shape that is visible, and the point grows.
    const readout = await page.innerText('.dec-readout')
    if (!title || readout.trim() !== title.trim()) problems.push(`decision figure: the readout does not show the focused point (${readout})`)
    const ring = await mark.$eval('.dec-ring', (r) => getComputedStyle(r).stroke)
    if (!ring || ring === 'none') problems.push('decision figure: a focused point shows no focus ring')
    const scale = await mark.evaluate((g) => getComputedStyle(g).transform)
    if (!scale || scale === 'none') problems.push('decision figure: a focused point is not emphasised')
    await page.keyboard.press('Tab')
    if ((await page.innerText('.dec-readout')).trim() === readout.trim()) problems.push('decision figure: the readout did not follow the focus to the next point')
  }
  // the marks of points on neither front are readable against the panel: at least 3:1 (WCAG 1.4.11)
  const none = await page.$('.dec-panels .dec-none circle:not(.dec-ring)')
  if (none) {
    const [fill, bg] = await none.evaluate((c) => [getComputedStyle(c).fill, getComputedStyle(c.closest('svg')).backgroundColor])
    const lum = (css) => {
      const m = css.match(/\d+(\.\d+)?/g).slice(0, 3).map(Number).map((v) => v / 255).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]
    }
    const [a, b] = [lum(fill), lum(bg)].sort((x, y) => y - x)
    if ((a + 0.05) / (b + 0.05) < 3) problems.push(`decision figure: a mark of a point on neither front has contrast ${((a + 0.05) / (b + 0.05)).toFixed(2)}:1 against the panel`)
  }
  // the points table lists every point of the case
  await page.click('.dec-points summary')
  const nPts = (await page.$$('.dec-points tbody tr')).length
  const nMarks = (await page.$$('.dec-panels figure:first-child .dec-mark')).length
  if (nPts === 0 || nPts !== nMarks) problems.push(`decision figure: the points table holds ${nPts} rows for ${nMarks} points`)
  const decText = await page.innerText('.decisions')
  if (/NaN|undefined|Infinity|\bnull\b/.test(decText)) problems.push('decision grades page shows NaN, undefined, Infinity or null')
  await page.unroute('**/data/latest/summary.json')
} catch (e) {
  problems.push(`navigation: ${e.message}`)
  ok = false
}

// Judge console errors now that all responses have settled. A bare "Failed to load resource: 404"
// with NO non-index 4xx is the optional data/index.json — expected, ignore. Everything else fatal.
for (const t of consoleErrors) {
  const isBare404 = /Failed to load resource/.test(t) && /404|Not Found/.test(t)
  if (isBare404 && bad4xx.length === 0) continue
  problems.push(`console.error: ${t}`)
}

await browser.close()
if (server) server.close()

if (problems.length || !ok) {
  console.error('BROWSER SMOKE FAILED:')
  for (const p of problems) console.error('  - ' + p)
  process.exit(1)
}
console.log('browser smoke OK: zero console/page errors, no NaN/blank, headline + table rendered')
