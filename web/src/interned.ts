/**
 * Read a published summary whose repeated fidelity blocks are stored once.
 *
 * The nightly writes the `args`, `substitutions` and `blis_kernel_provenance` blocks of a point's fidelity record once each in a
 * top-level table `interned`, and leaves `{ "$interned": "<key>" }` in the point (orchestrator/ingest/interned.py): 4,799 scored
 * points are 47 MB written this way and 143 MB written in full, and GitHub refuses a file over 100 MB. The shared blocks are put
 * back here, before anything else reads the summary, so every other part of the site sees the full record. A point's blocks that
 * share a key share one object, which also keeps the page's memory use down. A summary with no table is returned as it is.
 */
const TABLE = 'interned'
const REF = '$interned'
const BLOCKS = ['args', 'substitutions', 'blis_kernel_provenance'] as const

type Json = Record<string, unknown>

function isObject(v: unknown): v is Json {
  return v != null && typeof v === 'object' && !Array.isArray(v)
}

function fill(node: unknown, table: Json): void {
  if (Array.isArray(node)) {
    for (const v of node) fill(v, table)
    return
  }
  if (!isObject(node)) return
  const f = node.fidelity
  if ('point_id' in node && isObject(f)) {
    for (const name of BLOCKS) {
      const v = f[name]
      if (isObject(v) && Object.keys(v).length === 1 && REF in v) {
        const key = String(v[REF])
        if (!(key in table)) throw new Error(`fidelity.${name} refers to ${key}, which the summary's table does not hold`)
        f[name] = table[key]
      }
    }
  }
  for (const [k, v] of Object.entries(node)) if (k !== TABLE) fill(v, table)
}

/** The summary with every reference replaced by its block and the table removed (in place). */
export function expandInterned<T>(doc: T): T {
  if (!isObject(doc) || !isObject(doc[TABLE])) return doc
  const table = doc[TABLE] as Json
  delete doc[TABLE]
  fill(doc, table)
  return doc
}
