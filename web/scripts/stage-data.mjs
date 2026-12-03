// Stage the data the build/dev server serves into web/public/data.
//
// Production builds serve the published view: the Pages workflow stages the newest site-view artifact (index + latest +
// every retained snapshot, from the cluster store) into public/data before the build, and this hook leaves it alone. A
// plain local `npm run build` / `npm run dev` stages the committed data/ (index + latest; git holds no snapshots since
// issue #214, so the compare has no history), or the single-run test fixture when there is no committed data.
import { existsSync, rmSync, mkdirSync, copyFileSync, cpSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const webDir = join(dirname(fileURLToPath(import.meta.url)), '..')
const repoData = join(webDir, '..', 'data') // repo-root data/
const pub = join(webDir, 'public', 'data')
const fixture = join(webDir, 'testdata', 'render-fixture.summary.json')

// If a caller already staged public/data deliberately (e.g. the CI evaluate job stages just the
// run it produced, or the Pages workflow stages the newest site-view artifact), DON'T clobber it.
if (existsSync(join(pub, 'latest', 'summary.json'))) {
  console.log('[stage-data] public/data already staged — leaving it as-is')
  process.exit(0)
}

const hasRealData = existsSync(join(repoData, 'index.json')) && existsSync(join(repoData, 'latest', 'summary.json'))

rmSync(pub, { recursive: true, force: true })
mkdirSync(join(pub, 'latest'), { recursive: true })

if (hasRealData) {
  copyFileSync(join(repoData, 'index.json'), join(pub, 'index.json'))
  cpSync(join(repoData, 'latest'), join(pub, 'latest'), { recursive: true })
  const snaps = existsSync(join(repoData, 'snapshots'))
  if (snaps) cpSync(join(repoData, 'snapshots'), join(pub, 'snapshots'), { recursive: true })
  console.log(`[stage-data] staged the local data/ (index + latest${snaps ? ' + snapshots' : '; no snapshots'})`)
} else {
  copyFileSync(fixture, join(pub, 'latest', 'summary.json'))
  console.log('[stage-data] no committed data/ — staged the single-run test fixture (local fallback)')
}
