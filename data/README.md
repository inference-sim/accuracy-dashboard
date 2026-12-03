# data/

CI-produced snapshots live here (RFC §4.2). **Nothing in this directory is hand-authored.**

- `data/latest/summary.json` — the current snapshot the site fetches. First written by a
  nightly/`workflow_dispatch` CI run; every update is a CI commit (provable via `git log`).
- Snapshots (immutable history, one per run) are not in git: they live in the cluster store's archive and are
  served from the `site-view` artifact the nightly uploads (issue #214).

For local UI development, the render tests use `web/testdata/render-fixture.summary.json`
(a real signedprobe-derived snapshot, clearly labeled as a fixture — not the shipped artifact).
