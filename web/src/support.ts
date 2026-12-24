/**
 * The support levels (data/latest/support.json, written by orchestrator/steward/levels.py, format 1; design COV-14, COV-11): each
 * catalog chip and engine's level, the release whose prices it judged, its evidence, and a stewarded chip's band with its
 * interval. The band is shown beside the headline and is never part of it. Validation is loud, like the summary's.
 */
export const SUPPORT_URL = 'data/latest/support.json'
export const SUPPORT_FORMAT = 1

export type SupportFigure = 'too few points' | { median: number; ci95: [number, number] }
export interface SupportBand {
  points: number
  missing: number
  role_keys: number
  metrics: { ttft: SupportFigure; tpot: SupportFigure }
}
export interface Release {
  tag: string
  commit: string
}
export interface SupportLevel {
  chip: string
  engine: string
  level: 'priced' | 'calibrated' | 'steward-checked' | 'validated'
  judged: Release
  evidence: 'registry' | 'independent' | 'stewarded'
  reason: string
  calibrated: { holds: boolean; reason: string }
  stewarded: boolean
  refresh_lapsed: boolean
  prices_changed: string[]
  independent: SupportBand
  band: SupportBand | null
  /** A release grid's missing configurations; a candidate grid's only as a count, since its configurations are held (COV-7). */
  release_grids: { grid: string; judges: string; closed: boolean; missing: Record<string, unknown>[] }[]
  candidate_grids: { grid: string; closed: boolean; missing: number }[]
}
export interface SupportDoc {
  format: typeof SUPPORT_FORMAT
  release: Release
  min_points: number
  error_bound_pct: number
  levels: SupportLevel[]
}

export class SupportLoadError extends Error {}

export function validateSupport(raw: unknown): SupportDoc {
  if (raw == null || typeof raw !== 'object') throw new SupportLoadError('support.json is not a JSON object')
  const doc = raw as Record<string, unknown>
  if (doc.format !== SUPPORT_FORMAT) {
    throw new SupportLoadError(`support.json format is ${JSON.stringify(doc.format)}, this build renders ${SUPPORT_FORMAT}`)
  }
  if (!Array.isArray(doc.levels)) throw new SupportLoadError('support.json holds no levels')
  for (const l of doc.levels as Record<string, unknown>[]) {
    for (const k of ['chip', 'engine', 'level', 'judged', 'evidence', 'calibrated', 'independent', 'band']) {
      if (l == null || !(k in l)) throw new SupportLoadError(`support.json level ${JSON.stringify(l?.chip)} lacks "${k}"`)
    }
  }
  return raw as SupportDoc
}

export function shouldFetchSupport(view: string, doc: SupportDoc | null, error: string | null, inBrowser: boolean): boolean {
  return view === 'details' && doc == null && error == null && inBrowser
}

/** null when the site publishes no support.json (a 404, or a host that answers a missing path with the page). */
export async function fetchSupport(fetcher: typeof fetch = fetch, url: string = SUPPORT_URL): Promise<SupportDoc | null> {
  const r = await fetcher(url, { cache: 'no-cache' })
  if (!r.ok) return null
  let raw: unknown
  try {
    raw = await r.json()
  } catch {
    return null
  }
  return validateSupport(raw)
}
