/**
 * The parity table of `blis estimate` against `blis run` (data/parity/index.json, and one parity-<release>.json per release,
 * written by orchestrator/ingest/parity.py, format parity-1). Errors are natural logarithms: a level error is log(estimate / run)
 * at one point, a difference error is the estimate's log-ratio of two configurations of one case at one concurrency minus the
 * run's. A cell states the median, p90, p99 and max of the absolute error, and n. Validation is loud, like the summary's.
 */
export const PARITY_INDEX_URL = 'data/parity/index.json'
export const PARITY_FORMAT = 'parity-1'
export const PARITY_INDEX_FORMAT = 'parity-index-1'
export const PARITY_OBJECTIVES = ['ttft', 'tpot', 'throughput'] as const
export type ParityObjective = (typeof PARITY_OBJECTIVES)[number]

export interface ParityCell {
  objective: ParityObjective
  regime: string
  dataset: string
  engine: string
  n: number
  median: number
  p90: number
  p99: number
  max: number
  bias: number
}
export interface ParityDoc {
  format: typeof PARITY_FORMAT
  release: string
  commit: string | null
  harness_commit: string | null
  counts: {
    points: number
    answered: number
    refused: Record<string, number>
    forms: Record<string, number>
    difference_pairs: number
    difference_places_ambiguous: number
  }
  level: ParityCell[]
  difference: ParityCell[]
}

export class ParityLoadError extends Error {}
/** The site publishes no parity table (a 404, or a host that answers a missing path with the page): not a fault of the data. */
export class ParityNotPublished extends ParityLoadError {}

const isObj = (v: unknown): v is Record<string, any> => typeof v === 'object' && v !== null && !Array.isArray(v)

function validateCells(where: string, cells: unknown): ParityCell[] {
  if (!Array.isArray(cells)) throw new ParityLoadError(`parity: ${where} is not a list`)
  for (const c of cells) {
    const ok =
      isObj(c) &&
      (PARITY_OBJECTIVES as readonly string[]).includes(c.objective) &&
      ['regime', 'dataset', 'engine'].every((k) => typeof c[k] === 'string') &&
      ['n', 'median', 'p90', 'p99', 'max', 'bias'].every((k) => typeof c[k] === 'number' && Number.isFinite(c[k]))
    if (!ok) throw new ParityLoadError(`parity: a ${where} cell is malformed`)
  }
  return cells as ParityCell[]
}

export function validateParity(raw: unknown): ParityDoc {
  if (!isObj(raw) || raw.format !== PARITY_FORMAT) throw new ParityLoadError(`parity: format is not ${PARITY_FORMAT}`)
  if (typeof raw.release !== 'string' || !isObj(raw.counts)) throw new ParityLoadError('parity: no release or counts')
  validateCells('level', raw.level)
  validateCells('difference', raw.difference)
  return raw as unknown as ParityDoc
}

async function json(fetcher: typeof fetch, url: string): Promise<unknown> {
  const r = await fetcher(url, { cache: 'no-cache' })
  if (!r.ok) throw new ParityNotPublished(`${url} answered ${r.status}: no parity table is published for this site yet`)
  try {
    return await r.json()
  } catch {
    throw new ParityNotPublished(`${url} is not JSON: no parity table is published for this site yet`)
  }
}

/** The newest release's table: the last entry of the index. */
export async function fetchParity(fetcher: typeof fetch = fetch, url: string = PARITY_INDEX_URL): Promise<ParityDoc> {
  const index = await json(fetcher, url)
  if (!isObj(index) || index.format !== PARITY_INDEX_FORMAT || !Array.isArray(index.releases) || index.releases.length === 0)
    throw new ParityNotPublished(`${url} lists no release`)
  const last = index.releases[index.releases.length - 1]
  if (!isObj(last) || typeof last.json !== 'string' || /[\\/]/.test(last.json)) throw new ParityLoadError(`${url}: an entry names no file`)
  return validateParity(await json(fetcher, url.replace(/[^/]*$/, last.json)))
}
