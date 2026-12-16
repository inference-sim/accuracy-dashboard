"""Pull InferenceX rows from its public API (Discussion #28, "Point identity and ingest").

  /api/v1/availability       every (model slug, …, date) InferenceX has published
  /api/v1/benchmarks?model=  every row of one model, by its DISPLAY name

/benchmarks takes the display name, not the slug, and the API exposes no mapping. The site
ships it in its JavaScript, as a MODEL_REGISTRY-shaped entry per display name (SemiAnalysisAI/
InferenceX-app#1904): `"DeepSeek-R1-0528":{dbKeys:["dsr1"],label:"…",…}`, or `Ergo:{dbKeys:["ergo"],…}`
when the name is a plain JS identifier the minifier leaves unquoted. `display_names` reads
the dbKeys out of each entry, and a slug /availability lists that no entry's dbKeys hold is
reported, never guessed. Several slugs can share one entry (glm5 and glm5.1 are both dbKeys of
"GLM-5"); /benchmarks returns all of them, and rows are kept by slug.

The window is on the row's `date` (when it was measured), not `curve_date`. Everything goes
through an injectable `fetch(url) -> bytes`, so tests run offline.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atomic_write  # noqa: E402
import artifacts  # noqa: E402

BASE = "https://inferencex.semianalysis.com"
API = BASE + "/api/v1"

# A MODEL_REGISTRY entry's opening: `"DeepSeek-R1-0528":{…}`. dbKeys is read out of the balanced
# object this starts (_entry_object), not matched directly: it sits beside other keys whose own
# values may themselves be objects (specMethodLabels, releaseNames), so a flat regex over the
# whole entry would stop at the first nested "}" rather than the entry's own. The minifier drops
# the quotes from a display name that is a plain JS identifier (`Ergo:{dbKeys:["ergo"],…}`), so an
# unquoted key opening an object, right after "{" or ",", is an entry too.
_REGISTRY_ENTRY = re.compile(r'(?:"([A-Za-z][^"]*)"|(?<=[{,])([A-Za-z_$][\w$]*)):\{')
_DB_KEYS = re.compile(r'"?dbKeys"?\s*:\s*\[([^\]]*)\]')
_QUOTED = re.compile(r'"([^"]*)"')
# The older shape of the site's map: a flat object literal of slug -> display name, `{dsr1:"DeepSeek-R1-0528",…}`.
_MAP_ENTRY = re.compile(r'(?:"([a-z0-9][a-z0-9.\-]*)"|([a-z][a-z0-9]*))\s*:\s*"([^"]+)"')
_SCRIPT = re.compile(r'(/_next/static/[^"\'\s]+\.js)')
# An entry past this many characters is implausible (the old flat regex capped at the same
# figure); a scan that reaches it is either not a registry entry or malformed JS elsewhere (a
# stray '"' or "{" inside a regex or template literal) throwing off the brace depth -- either
# way, give up rather than rescan toward EOF for every later "x":{ match.
_MAX_ENTRY = 20000


def _entry_object(js: str, open_brace: int) -> str:
    """The object literal opening at js[open_brace] == "{", through its matching close brace,
    within _MAX_ENTRY characters. Braces inside a "…" string (escapable with a backslash) don't
    count towards the depth. "" if it doesn't close in time: not a registry entry."""
    depth, i, in_string, escaped = 0, open_brace, False, False
    end = min(len(js), open_brace + _MAX_ENTRY)
    while i < end:
        c = js[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
        elif c == '"':
            in_string = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return js[open_brace:i + 1]
        i += 1
    return ""


def http_fetch(url: str, timeout: int = 120) -> bytes:
    """The body, decompressed: the API and site gzip their responses. Retried like every other
    fetch (clients._get_bytes); an outage that outlasts the retries stops the pull."""
    import clients
    return gunzip(clients._get_bytes(url, {"Accept-Encoding": "gzip", "User-Agent": "accuracy-dashboard-ingest"},
                                     timeout))


def gunzip(body: bytes) -> bytes:
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


def decode(body: bytes):
    """JSON from a body that may or may not be gzip-encoded."""
    return json.loads(gunzip(body))


def parse_display_map(js: str, slugs: set[str]) -> dict[str, str]:
    """The slug -> display map from a site script: every MODEL_REGISTRY entry whose dbKeys name
    one of `slugs`, mapped to that entry's display name. Entries for slugs we don't know, and
    any dbKeys-less match of the `"…":{` or `{Name:{` / `,Name:{` pattern, are ignored. A script with no such entry is read as the flat
    slug -> name object literal the site used before."""
    found: dict[str, str] = {}
    for m in _REGISTRY_ENTRY.finditer(js):
        name, open_brace = m.group(1) or m.group(2), m.end() - 1
        db_keys = _DB_KEYS.search(_entry_object(js, open_brace))
        if not db_keys:
            continue
        for slug in _QUOTED.findall(db_keys.group(1)):
            if slug in slugs:
                found[slug] = name
    if found:
        return found
    # No registry entry names a slug: the flat shape the site had before, the object literal that names the most of them.
    for obj in re.finditer(r"\{[^{}]{0,20000}\}", js):
        flat = {}
        for m in _MAP_ENTRY.finditer(obj.group(0)):
            slug = m.group(1) or m.group(2)
            if slug in slugs:
                flat[slug] = m.group(3)
        if len(flat) > len(found):
            found = flat
    return found


def display_names(fetch, slugs: set[str]) -> dict[str, str]:
    """Read the slug -> display map the site itself uses. The registry can be split across
    scripts, so entries are unioned across every one fetched, not just the best single script."""
    html = gunzip(fetch(BASE + "/")).decode("utf-8", "replace")
    found: dict[str, str] = {}
    for path in sorted(set(_SCRIPT.findall(html))):
        found.update(parse_display_map(gunzip(fetch(BASE + path)).decode("utf-8", "replace"), slugs))
        if len(found) == len(slugs):
            break
    return found


@dataclass
class Pull:
    """One API pull: the rows in the window and what couldn't be pulled."""
    rows: list[dict] = field(default_factory=list)
    unnamed_slugs: list[str] = field(default_factory=list)   # in /availability, not on the site
    undated: list[dict] = field(default_factory=list)        # rows whose date doesn't parse
    window: tuple[str, str] = ("", "")


# No age limit (COV-2): a pull holds every row up to today, and the measured date is a slice attribute, not a gate.
# A window is still available, as an explicit N-day cut: today-(N-1) <= measured_date <= today, both ends included.
WINDOW_DAYS = None


def window_bounds(today: date, window_days: int | None = WINDOW_DAYS) -> tuple[date, date]:
    """The [start, end] of a window ending today, both inclusive. end is today; start is today-(N-1), or the
    earliest representable date when there is no limit. One definition, so the pull, the store prune, the live view
    and the not-scored list can never disagree on what "in the window" means."""
    if window_days is None:
        return date.min, today
    return today - timedelta(days=window_days - 1), today


def in_window(measured_date, today: date, window_days: int | None = WINDOW_DAYS) -> bool:
    """The single predicate every stage uses: is `measured_date` within the window ending `today`? A date that
    doesn't parse is never in the window; a date after today is not yet."""
    start, end = window_bounds(today, window_days)
    try:
        d = date.fromisoformat(str(measured_date)[:10])
    except ValueError:
        return False
    return start <= d <= end


def pull(fetch, *, today: date, window_days: int | None = WINDOW_DAYS) -> Pull:
    """Every row of every framework measured up to today (within the N-day window ending today when one is given,
    both ends included), for every model InferenceX lists. Which frameworks the harness scores is
    engines.py's table, not this pull's. Sorted by row id, so a pull is order-stable."""
    start, end = window_bounds(today, window_days)
    avail = decode(fetch(API + "/availability"))
    slugs = {a["model"] for a in avail
             if in_window(a.get("date"), today, window_days)}
    names = display_names(fetch, slugs) if slugs else {}
    if slugs and not names:
        # Nothing at all named: the site changed shape, not the data. Fail rather than
        # publish an empty pull.
        raise RuntimeError("no slug -> display-name map found in the InferenceX site scripts")
    out = Pull(unnamed_slugs=sorted(slugs - set(names)), window=(start.isoformat(), end.isoformat()))
    seen = set()
    for display in sorted(set(names[s] for s in slugs if s in names)):
        rows = decode(fetch(API + "/benchmarks?model=" + urllib.parse.quote(display)))
        if isinstance(rows, dict) and "error" in rows:
            raise RuntimeError(f"/benchmarks?model={display}: {rows['error']}")
        for r in rows:
            if r.get("model") not in slugs or str(r["id"]) in seen:
                continue
            try:
                date.fromisoformat(str(r.get("date"))[:10])
            except ValueError:
                seen.add(str(r["id"]))
                out.undated.append(r)      # kept and reported, never silently dropped
                continue
            if in_window(r.get("date"), today, window_days):
                seen.add(str(r["id"]))
                out.rows.append(r)
    out.rows.sort(key=lambda r: int(r["id"]) if str(r["id"]).isdigit() else str(r["id"]))
    return out


def server_log(fetch, row_id) -> str | None:
    """The API's /server-log for a row (the vLLM log for single-turn rows; agentic rows carry
    the client's log here, not the server's)."""
    doc = decode(fetch(f"{API}/server-log?id={row_id}"))
    text = doc.get("serverLog") if isinstance(doc, dict) else None
    return text or None


class KeptServerLogs:
    """A `fetch` that keeps every /server-log the API serves (store/server-logs/<row id>.json.gz) and answers from the
    kept copy after, so a log the API later drops (404, 413) is still read (discussion #207).
    A row's log is a fact about its measurement and does not change. Only a response carrying a log is kept; an empty
    one is asked again next night. Every other URL goes to `fetch` untouched."""

    def __init__(self, fetch, store_dir):
        self.fetch, self.dir = fetch, Path(store_dir)

    def __call__(self, url: str, *a, **k) -> bytes:
        prefix = f"{API}/server-log?id="
        if not url.startswith(prefix):
            return self.fetch(url, *a, **k)
        row_id = url[len(prefix):]
        if not row_id.isdigit():
            return self.fetch(url, *a, **k)
        path = self.dir / f"{row_id}.json.gz"
        if path.is_file():
            return gzip.decompress(path.read_bytes())
        body = gunzip(self.fetch(url, *a, **k))
        doc = json.loads(body)
        if isinstance(doc, dict) and doc.get("serverLog"):
            atomic_write.write_bytes(path, artifacts.stable_gzip(body))
        return body


_RUN = re.compile(r"/actions/runs/(\d+)(?:/attempts/(\d+))?")


def run_of(row: dict) -> tuple[str, int] | None:
    """(GitHub Actions run id, attempt) from a row's run_url; attempt 1 when unstated."""
    m = _RUN.search(str(row.get("run_url") or ""))
    if not m:
        return None
    return m.group(1), int(m.group(2) or 1)
