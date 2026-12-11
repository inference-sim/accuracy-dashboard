# data/

CI-produced snapshots live here (RFC §4.2). **Nothing in this directory is hand-authored.**

- `data/latest/summary.json` — the current snapshot the site fetches. First written by a
  nightly/`workflow_dispatch` CI run; every update is a CI commit (provable via `git log`).
- `data/latest/overview.json` — the Overview page's data (`schemas/overview.v2.json`), derived from that night's `summary.json` by
  `orchestrator/build_overview.py`: every graded point (multi-node left out) with the per-point values the page aggregates, the
  tables they reference, and the summary's decisions block. It holds no aggregate of its own, and its `summary.sha256` names the
  summary it was built from; the nightly checks both before publishing it and removes it if either check fails. A night without
  it still publishes, but ends red (the `overview-check` job), and the site opens Details with a notice until a night writes it.
- Snapshots (immutable history, one per run) are not in git: they live in the cluster store's archive and are
  served from the `site-view` artifact the nightly uploads (issue #214).

For local UI development, the render tests use `web/testdata/render-fixture.summary.json`
(a real signedprobe-derived snapshot, clearly labeled as a fixture — not the shipped artifact).
