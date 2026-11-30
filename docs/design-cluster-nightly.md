# Design: running the nightly on the `blis` OpenShift namespace with a persistent store

Status: approved, revision 5 (2026-11-30). Scope: `api-nightly.yml` and `pages.yml`; the other workflows are unchanged. Revision 2 addresses the review in discussion #207: the late scheduled trigger (3.3), snapshot pruning against the store (4.1, 4.2), where `publish` runs and where `PUBLISH_PAT` lives (5.2, 5.3), and atomic writes on the publish side (4.3). Revision 3 addresses the second review: `promote` replaces the prior manifest before it flips `current` (4.2 item 8, 4.3), and `pages:build` moves back to `ubuntu-latest`, reading the promoted view from an Actions artifact so front-end deploys no longer depend on the cluster (5.2, 5.5). Revision 4 addresses the third review: rollback is a workflow that republishes a kept view to Pages and git, not a symlink flip (4.5); an archived snapshot is corrected by superseding it, not rewriting it (4.5); raw points are backed up nightly (4.4); the trigger token's scope is stated precisely (3.3, 5.3); and a watchdog opens an issue when the cluster trigger misses a night (3.3). Revision 5 comes from implementation: the store keeps raw upstream responses rather than frozen points, because a frozen entry holds fields derived from the night's vLLM ref and code (4.1, 4.2 items 1 to 3), which also removes the prior manifest from `promote` (4.2 item 8, 4.3).

## 1. Why

The nightly freezes everything scoring needs at pull time (`orchestrator/ingest/pull.py`: server log, launch config, client export, command) so that `score` never touches the network. A frozen point is immutable: `plan_incremental` reuses a point when its id and records match a prior manifest. But on a GitHub-hosted runner the pull directory (`$RUNNER_TEMP/pull`) is thrown away after every run, so that reuse never fires across nights. Only the agentic artifact zips survive, through `actions/cache`, under a key that is saved only when `run-night` succeeds.

What that costs, from run 46419284044 (2026-11-30, the last success), the scheduled runs of 2026-11-16 to 2026-11-30, and the workflow's own notes:

| Fact | Source |
|---|---|
| `pull: reuse 0 frozen, freeze 1036 fresh`: nothing frozen is reused across nights | run log |
| A cold BLIS-release night is ~4.5 h, "mostly artifact downloads", against a 345 min job cap | `api-nightly.yml` comments |
| 12,538 anchor units are G5 "no longer in the API feed"; artifacts and job logs expire after ~90 days | run log, `pull.py` |
| The dump lane scored 6,785 units in 2 h 44 min on 2 workers (CPU-bound, not download-bound) | run log |
| A cold dump-extract cache streams 31 GB of zstd parts again | `.github/actions/dump-extract` |
| The pull was OOM-killed on the 16 GB runner, so download workers were cut from 8 to 4 | `api-nightly.yml` comments |
| `data/` committed nightly grows `.git` by ~6.5 MB per active night (~2 GB/year) | `api-nightly.yml` comments |
| Scheduled runs are created 8 to 11.5 h after the `43 4 * * *` cron (12:51 to 16:12 UTC); `createdAt` equals `startedAt` | `gh run list -e schedule` |

The last row matters for placement: the run is created late, before any runner is asked for, so it is GitHub's scheduler that is late, not runner capacity. Moving jobs to the cluster does not fix it; a trigger owned by the cluster does (3.3).

So the migration fixes three things: a persistent store removes repeated downloads and keeps data that upstream deletes (expired artifacts and logs, rows that leave the API feed); a bigger pod speeds up the dump lane, the longest step; and a cluster-side trigger starts the night on time.

## 2. What the namespace has today

Checked with `oc` against `api.pokprod001.ete14.res.ibm.com`, project `blis`:

- **ARC is already installed** (Helm `gha-runner-scale-set-controller` 0.15.1) with five runner scale sets: `blis-ci-small` (4 CPU / 16 Gi, max 20), `blis-ci-large` (16 CPU / 48 Gi, max 3), `blis-ci-oracle`, `blis-ci-agents`, `blis-ci-pr-review`. All are registered to `https://github.com/inference-sim/inference-sim`, not to this repository, and authenticate with a PAT in secret `blis-ci-github`. Every runner uses `emptyDir` volumes only.
- **Quota `blis-ci`: `persistentvolumeclaims: "0"`** and **`services: "1"` (already used by `litellm-proxy`)**. Both block this design until an admin raises them. CPU/memory headroom is large (218 CPU / 585 Gi requests, ~1 CPU used).
- Storage classes with RWX: `ibm-spectrum-scale-fileset` (default, expandable), `nfs-client-pokprod`, `longhorn`.
- I can create PVCs, CronJobs, Deployments and Routes (RBAC says yes); only the quota stops PVCs and Services.

## 3. Recommendation: keep GitHub Actions as the orchestrator, run the store-touching jobs on an ARC runner

```
CronJob nightly-trigger (ns blis, 04:43 UTC)  --workflow_dispatch-->  api-nightly.yml

GitHub Actions (dispatch, schedule fallback, secrets, logs, Pages)
  resolve        ubuntu-latest               reads only git; skips a fallback run when tonight already ran (3.3)
  run-night      blis-dashboard-nightly      ARC pod, /store read-write; writes only to a staging view (4.3)
  promote        blis-dashboard-nightly      validates staging, archives snapshots, replaces the prior, flips current, uploads "site-view" (5.2)
  publish        ubuntu-latest               PUBLISH_PAT; pushes state/ + data/latest/ + data/supplemental/ (5.2)
  pages:build    ubuntu-latest               stages the newest "site-view" artifact, uploads the Pages artifact (5.2)
  pages:deploy   ubuntu-latest               unchanged
```

Rule for placement: a job runs on the ARC set if and only if it reads or writes `/store`. `publish` does neither (it takes the night's git-bound files as an Actions artifact, as today), so it stays hosted and `PUBLISH_PAT` never reaches the cluster (5.3). Neither does `pages:build`: `promote` hands it the promoted view as an Actions artifact, so a front-end change deploys without the cluster (5.5).

Why this over a native CronJob or Tekton pipeline:

- The workflow already encodes a lot of policy (self-dispatch over the release backlog, dry run, previews on scratch branches, the publish validations, the ruleset-bypass PAT). Moving the runner keeps all of it; moving to a CronJob means rewriting it.
- Provenance (X8) records `GITHUB_SHA` as the harness commit, and `harness/run.sh` refuses a dirty checkout. A runner still does `actions/checkout`, so nothing about provenance changes.
- The team already runs ARC in this namespace, so there is an operator and a Helm pattern to copy.

### 3.1 The runner scale set

A sixth Helm release, `blis-dashboard-nightly`, copied from `blis-ci-large`, with:

- `githubConfigUrl: https://github.com/inference-sim/accuracy-dashboard` (or the org URL, if the PAT can register org runners); the PAT needs admin on this repository to register runners.
- `minRunners: 0`, `maxRunners: 1`. The workflow's `concurrency: api-nightly` group already serializes runs across branches, and one writer is what the store needs (4.3). A cold pod costs minutes (image pull, scheduling); the trigger fires on time (3.3), so this is not worth 16 CPU / 32 Gi reserved all day. Pre-pulling the runner image on the node pool shortens it further.
- A volume `store` from PVC `ix-store`, mounted at `/store`, beside the existing `emptyDir` work volume.
- A runner image with Go (from `harness/harness.pin`), Python 3.13, `zstd`, `git` and Node 22 baked in. Two reasons: OpenShift's restricted SCC runs as a random non-root UID, so `sudo apt-get install zstd` in `dump-extract` fails; and `setup-python` on a self-hosted runner needs a writable tool cache. Pin the image by digest, as the existing sets do.
- `fsGroup`/group-writable permissions on `/store` so the random UID can write (Spectrum Scale and NFS both honor group bits).

### 3.2 Egress

The run reaches `inferencex.semianalysis.com`, `api.github.com`, `github.com` (release parts and blob redirects), `registry-1.docker.io`, `auth.docker.io` and `huggingface.co`. The existing runners prove GitHub egress; the other hosts need one smoke run from a pod in the namespace before cutover.

### 3.3 Triggering on time

The late start is GitHub's `schedule` queue: a scheduled run is created hours after its cron time, before any runner is involved. So the cluster owns the clock:

- **CronJob `nightly-trigger`** in `blis`, `schedule: "43 4 * * *"`, `timeZone: Etc/UTC`, `concurrencyPolicy: Forbid`. A tiny image calls `POST /repos/inference-sim/accuracy-dashboard/actions/workflows/api-nightly.yml/dispatches` with `ref: main`, and retries with backoff for up to 30 minutes on a 5xx. `workflow_dispatch` runs are created when the request is accepted, not queued like `schedule`. Rollout step 5 measures this: the CronJob logs its request time, compared with the run's `createdAt`.
- **Token:** a fine-grained PAT (or GitHub App installation token) scoped to this one repository with `actions: write` only, in a namespace secret. That permission is wider than "start workflows": it also covers canceling and re-running runs, deleting runs, logs and artifacts, managing caches, and enabling or disabling workflows. It grants no contents write and no ruleset bypass, so it cannot change code, `state/` or published data. The worst case is sabotage, not tampering: deleting `site-view` artifacts (then `pages:build` refuses and Pages keeps serving the last deploy, 5.5) or disabling `api-nightly.yml` (caught by the watchdog below). Give it a 90-day expiry, rotate it on a calendar reminder, and prefer a GitHub App when one can be installed, since its tokens are short-lived.
- **`schedule` stays as a fallback**, moved to `43 12 * * *`. `resolve` exits early on a `schedule` event when a run of `api-nightly.yml` already started on this UTC date (one `gh run list` call), so a working CronJob makes the fallback a no-op, and a broken one (cluster down, token expired) still gets a late night instead of none. Should both ever run, the `concurrency` group serializes them and the second finds nothing new (the no-op row of the trigger table).
- **Watchdog, so a broken trigger is noticed.** The fallback hides a broken CronJob: nights still happen, 8 hours late, and nobody is told. A separate workflow, `nightly-watchdog.yml` (`schedule: "43 13 * * *"`, `ubuntu-latest`, `GITHUB_TOKEN` with `actions: read` and `issues: write`), checks whether today's UTC date has a `workflow_dispatch` run of `api-nightly.yml` from the trigger's actor. If not, it opens an issue labeled `nightly-trigger` (or comments on the open one) with the last trigger-created run and whether `api-nightly.yml` is enabled; it closes the issue on the first good day. Checking the outcome on GitHub's side catches every failure mode at once: cluster down, CronJob failing, token expired or revoked, workflow disabled. It runs on GitHub's late `schedule` queue too, so the alert arrives the same day, hours late, which is fine for an alert. If the cluster has user-workload monitoring, an alert on the CronJob's failed Jobs is a faster second signal, not a replacement.
- The backlog self-dispatch in `publish` (`gh workflow run api-nightly.yml`) is unchanged.

## 4. The store

### 4.1 Layout

```
/store
  artifacts/<artifact_id>.zip     GitHubArtifacts.download cache (replaces actions/cache ix-artifacts-*)
  listings/<run_id>.json          each run's artifact listing as last seen; used after GitHub drops the run
  runs/<run_id>.json              a completed run's commit
  joblogs/<run>/<attempt>.zip     a completed run attempt's log archive, with <attempt>.jobs.json
  server-logs/<row_id>.json.gz    the API's /server-log for a row; used after the API stops serving it
  dump-extract/<cache-key>/       anchor extract of the pinned dump (replaces the dump-extract actions/cache)
  corpora/  corpus-cache/         AgentX corpora by sha256, and the replay parse cache
  builds/<blis-ref>/blis          built simulator per tag or commit (optional)
  site/
    archive/snapshots/<id>/       every snapshot ever promoted; write-once, never pruned
    archive/superseded.json       snapshot ids retired by a correction, each with its replacement and reason (4.5)
    hold                          present while a rollback is in effect; holds publishing (4.5)
    views/<run_id>/               a complete published view: index.json, latest/, supplemental/, snapshots/ (newest keep_api)
    current -> views/<run_id>     symlink; the only thing readers resolve; flipped by one rename(2)
    staging/<run_id>/             the view a night is building; becomes views/<run_id> on promote
    uploaded/<run_id>             marker: this view's site-view artifact was uploaded
  .lock                           single-writer guard
```

Two stores of snapshots, on purpose: `archive/` is history and is never pruned; a view is what the UI's run picker shows and is pruned to `keep_api` exactly as today. Snapshot files in a view are hardlinks to `archive/`, so a view costs almost nothing and pruning a view never deletes history.

Expected size is small: the artifact cache today is ~0.3 GB, the dump extract ~50 MB, `state/dump` 70 MB, a view ~250 MB of which the snapshots are shared links. Request 100 Gi on `ibm-spectrum-scale-fileset` (expandable) and revisit after a month.

### 4.2 Code changes

Pull side:

1. **`--store DIR` on `cli.py pull` and `cli.py nightly`: keep raw upstream responses, not frozen points.** A frozen manifest entry is not only raw data: `freeze_point` records the build's commit distance against the night's vLLM ref, which moves with each BLIS release, plus recipe checkpoints and reasons, and `score` reads them as stored. Reusing entries across nights would score a new release against a stale distance. So the store keeps what upstream serves (layout in 4.1), and every night freezes the points it scores again from those bytes, with that night's code and ref. A night downloads only what it has never seen. Each kind is used after upstream drops it: a run's listing is merged with the kept one and used when the run is gone (404, 410); an artifact whose zip is kept is never treated as expired; a completed run's commit and log archive are read from the store; a kept server log answers before the API does. A run still in progress is not kept, since its log archive is still growing.
2. **Nothing derived is shared across nights.** The work dir stays per run and is thrown away as today, `plan_incremental` and `pull_manifest_sha256` are unchanged, and `--prior` stays a `cli.py pull` option for local use. Freezing from local bytes is CPU work, small next to scoring.
3. **Writes to the store are atomic** (`orchestrator/atomic_write.py`: temp file in the same directory, `fsync`, `os.replace`), so a killed pod leaves no partial file and concurrent writers of one path never share a temp file.
4. **Flags, not code:** `--cache /store/artifacts`, `--corpus-cache /store/corpus-cache`, `--corpus-dir /store/corpora`, `dump-extract` `out: /store/dump-extract/<key>` with the existing `verify` step kept as the integrity check.
5. **More workers on the bigger pod:** `--download-workers 8` (the OOM that forced 4 was on 16 GB; the pod has 48 Gi) and `--dump-workers` around 12. The dump lane is the 2 h 44 min step, and it is CPU-bound.

Publish side:

6. **The night writes only to staging.** `run-night` passes `--data-dir /store/site/staging/<run_id>`. That directory is seeded from `current` before the night: `index.json`, `latest/` and `supplemental/` are copied (real copies, never hardlinks, see 4.3), and `snapshots/` is hardlinked from the current view. `update_index.build_index()` (`update_index.py:84-85`) still runs `shutil.rmtree` on API snapshots past `keep_api`, but only inside staging, where it unlinks the view's links; the inodes in `archive/` survive. `keep_api` stays 5 for the picker; raising it is now a UI choice, not a storage cost.
7. **Atomic writes in the site path.** `nightly_run._write_summary` (`nightly_run.py:151-157`) and `update_index.main`'s write of `index.json` (`update_index.py:114`) become write-to-temp in the same directory, `fsync`, then `os.replace`. Staging already keeps a killed pod away from `current`; this also means an in-place write can never truncate a file that another tree links to (a hardlinked `summary.json` written with `write_text` would corrupt every tree sharing the inode).
8. **`promote` (new script, `orchestrator/nightly/promote.py`):** run the publish job's existing validations against staging (well-formed `index.json` and `latest/summary.json`, `validate_summary_v2.py`, the COV-7 coverage and backlog checks, not experimental, every dump snapshot byte-identical to `current`'s); link each new snapshot directory into `archive/` (refuse if the id exists there with different content: snapshots are write-once); rename `staging/<run_id>` to `views/<run_id>`; point a temp symlink at the view and `rename(2)` it over `current`; upload `views/<run_id>` (dereferenced) as the Actions artifact `site-view` (5.2); finally write `uploaded/<run_id>`. Nothing about the pull needs recording: the raw responses a night fetched are in the store the moment they arrive, so a night that fails before `promote` still saves the next one its downloads. Keep the last 7 views as rollback targets and delete older ones; flipping `current` alone does not roll back Pages, which reads the artifact, so rollback is its own workflow (4.5). While `/store/site/hold` exists, `promote` does nothing: it archives nothing, flips nothing and uploads nothing. Idempotent: run again on a promoted run id, it finishes whatever step is missing (flip, upload) and otherwise does nothing.

### 4.3 Integrity and concurrency

- **One writer:** the `concurrency` group, `maxRunners: 1`, and `flock /store/.lock` held by `run-night` and `promote`.
- **Readers see only complete views.** Nothing writes inside `views/` or `archive/` after promote. `current` changes only by `rename(2)` of a symlink in one directory, which is atomic on a local POSIX filesystem, on Spectrum Scale, and on an NFS server. `promote` uploads `site-view` from `views/<run_id>`, not through `current`, so the upload reads one fixed, complete view.
- **A pod killed mid-night** (the OOM in section 1) leaves an orphan `staging/<run_id>/`; `current` is untouched. The next `run-night` deletes staging directories whose run is not in progress before it seeds its own.
- **A pod killed mid-promote** leaves either the old or the new `current`, never a partial one. Every crash point is safe: before the rename into `views/`, nothing published has changed; between the rename and the flip, the new view exists and the site still shows the old one; between the flip and the upload, the store is current and Pages is one night behind. The next `run-night` first checks for the newest view in `views/` that `current` does not point at, or that has no `uploaded/` marker, and if so runs `promote` on that run id to finish it before seeding its own staging. While a hold is in effect this check does nothing.
- **Kept upstream data:** every file is written atomically (4.2 item 3), and a kept artifact zip is addressed by its immutable id, so a kill leaves no partial or mixed file.
- **Copy, never link, anything a night rewrites** (`index.json`, `latest/`, `supplemental/`). Only write-once snapshot files are shared by hardlink. Item 7 makes this belt and braces rather than the only defense.
- **Previews** (`sim_commit`) may read the store and add new points (they are measurements, not results), but write their view to `staging/` and never run `promote`; their data goes to the scratch branch as today.

### 4.4 Backup

With a store, the kept upstream data (`artifacts/`, `listings/`, `runs/`, `joblogs/`, `server-logs/`) becomes the only copy of what upstream has deleted, and `site/archive/` the only complete copy of the snapshot history. The `site-view` artifacts give the rendered view 14 days of copies on GitHub, but they hold no raw data, so the backup has to cover it on its own.

- **Nightly, incremental:** a CronJob at 12:00 UTC (after a normal night has promoted) copies every file under the kept upstream directories and every `site/archive/snapshots/<id>/` not yet in the backup, plus `site/archive/superseded.json` and the `current` view (dereferenced). Kept files are write-once by name (a listing is the one file rewritten, and it only grows), so "not yet in the backup" is a listing plus a size check, and a night adds tens of MB at most. Data the cluster fetched is backed up within about a day, well inside the ~90 days before upstream expires it.
- **Weekly, full:** the same set as a fresh copy, so a restore never depends on a long incremental chain, with the last 4 kept.
- **Where:** object storage outside the cluster. A second PVC on the same cluster and storage backend protects against a deleted or corrupted volume, not against losing the cluster or the filesystem, so it is a fallback only if object storage is not available.
- The caches can be rebuilt and are not backed up.

### 4.5 Rollback and correction

**Rollback** undoes a bad night that has already been published. Since revision 3, Pages reads the newest `site-view` artifact, not `current`, and `publish` has already pushed the night's `data/latest/` to `main`, so a symlink flip on the PVC would only roll back the internal view (5.6) and the next night's seed, leaving Pages, git and the internal view disagreeing. Rollback is therefore a workflow, `rollback.yml` (`workflow_dispatch`, inputs `view`: a run id in `views/`, and `reason`):

1. **`restore`** (ARC set, under `flock`): check that `views/<view>` exists and passes `promote`'s validations, write `/store/site/hold` (view, reason, actor, time), flip `current` to `views/<view>`, and upload that view as a new `site-view` artifact from this run. It is now the newest `site-view`, so every later `pages:build`, including one started by a push to `web/**`, keeps serving it without a special case.
2. **`revert-git`** (`ubuntu-latest`, `PUBLISH_PAT`, as `publish` today): download the artifact and push its `latest/` and `supplemental/` to `main`, so `checks.yml`'s `web` job and the site render the same data.
3. **dispatch `pages.yml`** with the new input `site_view_run` set to this run, and log it. That input also lets anyone pin a specific `site-view` run by hand; without it, `pages:build` takes the newest from `api-nightly.yml` or `rollback.yml` on `main`.

After a rollback, Pages, git's `data/latest/` and the internal view all show the same view. While the hold is in effect, nights still run and pull, so the store keeps fetching and nothing upstream deletes is lost; `promote` does nothing (4.2 item 8) and `publish` is skipped. Releasing the hold is `rollback.yml` with `release: true` once the cause is fixed: it deletes `hold` and dispatches `api-nightly.yml` with the new input `rescore_window: true`. A full rescore is needed because git's `state/last-run-api.json` is still ahead of the restored view, so an incremental night would skip the delta that was rolled back. A held view expires from Actions after 14 days like any other; a hold that lasts longer needs `rollback.yml` re-run to upload it again.

**Correction** replaces a snapshot that was published with a real scoring bug. Archived snapshots stay write-once and `promote` keeps refusing to overwrite one: history should show that a correction happened, not silently change. Instead, after the fix lands, dispatch `api-nightly.yml` with `rescore_window: true` and `supersede: <ids>`. The night rescores and produces new snapshots under new ids, and `promote` appends `{old, new, reason, run}` to `archive/superseded.json` (temp file, `os.replace`) before it flips `current`. `update_index` leaves superseded ids out of every view, so the run picker shows only the corrected snapshot, while `archive/` keeps both for audit. A superseded id can never be archived again.

## 5. Rendering and serving: the cluster posts to GitHub

Decision: published data lives in the cluster (`/store/site/`), and the cluster pushes it out to GitHub. GitHub never reaches in.

### 5.1 Why the direction matters

- **Outbound works.** ARC is outbound-only: the listener long-polls GitHub for jobs, and runner pods push logs, artifacts and git commits back. Any job on the namespace's runner set can mount `/store` and post to GitHub.
- **Inbound almost certainly does not.** Routes live under `*.apps.pokprod001.ete14.res.ibm.com`, which resolves to `129.34.98.41`, an IBM-owned address that is very likely behind the corporate firewall. GitHub-hosted runners, Pages and outside browsers should be assumed unable to fetch from the cluster. One `ubuntu-latest` dispatch that runs `curl -sI` against a test Route would confirm it; even if it were reachable, exposing a Route publicly is an IBM security-policy question.

### 5.2 The flow

```
ns blis (ARC, /store)                                   GitHub (hosted)
  run-night  seed staging from current; score;
             write staging; upload artifact "night"
             (state/, data/latest/, data/supplemental/)
  promote    validate staging; archive snapshots;
             flip current;
             upload artifact "site-view"
                                                        publish  download "night"; checks.sh; git push
                                                                 with PUBLISH_PAT; dispatch pages.yml
                                                        pages:build   download newest "site-view";
                                                                      stage it into web/public/data;
                                                                      npm run build; upload-pages-artifact
                                                        pages:deploy  deploy to Pages
```

- **Order: promote, then push.** `promote` needs no credential, and the validations it runs are the ones `publish` runs today, so a bad night is refused before anything changes. If `promote` fails, nothing is pushed and the night is lost, as today. If the push fails after a promote, the store is a night ahead of git's `state/last-run-api.json`; the next night detects the same delta again and rescores it into a view that already holds it. That is the workflow's existing rule for a missing state file, "wasted, not wrong", provided the IX-only merge is idempotent per point id; rollout step 4 adds a test for exactly that case.
- `publish` keeps its unpack and `checks.sh` steps for the git-bound files, and drops the dump-snapshot comparison (snapshots no longer go to git; `promote` checks them against `current`).
- The `push` trigger on `data/**` no longer fires for snapshot changes, so `publish` keeps dispatching `pages.yml` explicitly. A push to `web/**` still triggers a build, on `ubuntu-latest` as today.
- **`pages:build` stays hosted.** It replaces today's "stage the committed `data/`" step with: find the newest unexpired `site-view` artifact of `api-nightly.yml` or `rollback.yml` on `main` (one `gh api .../actions/artifacts?name=site-view` call; the job gets `actions: read`), or the one from the run named by the new `site_view_run` input when given (4.5), download it into `web/public/data`, and log its run id. The existing guards (refuse without `index.json`, `latest/summary.json` and at least one snapshot) stay as they are. Previews never run `promote`, so they never upload a `site-view`. The artifact is the full view (~250 MB, hardlinks dereferenced) with `retention-days: 14`, about 3.5 GB of artifact storage at one upload a night.

### 5.3 Credentials on the cluster

| Credential | Where | Can do |
|---|---|---|
| ARC registration PAT (exists, `blis-ci-github`) | namespace secret, read by the ARC controller | register runners |
| Trigger token (new) | namespace secret, read by `nightly-trigger` | `actions: write` on this repository: start, cancel and re-run runs; delete runs, logs and artifacts; manage caches; enable or disable workflows. No contents write (3.3) |
| Job `GITHUB_TOKEN` | the runner pod, for the job's lifetime | what the job's `permissions:` grant: `contents: read` |
| `PUBLISH_PAT` (ruleset-bypass push to `main`) | GitHub secret, hosted `publish` and `rollback.yml`'s `revert-git` jobs only | **never on the cluster** |
| Watchdog `GITHUB_TOKEN` | hosted `nightly-watchdog.yml` | `actions: read`, `issues: write` |

Keeping `publish` hosted is what keeps the ruleset-bypass credential off a long-lived pod that mounts a shared volume. A compromise of the ARC pod can corrupt the store (backup, 4.4) and open a deploy of bad data, but cannot push to `main`.

### 5.4 What stays in git

- **`state/`** (`last-run-api.json`, `scored-releases.json`, `dump/`, `gate/`): small, and reviewable in history.
- **`data/latest/`** (~6.5 MB): `checks.yml`'s `web` job (lines 288-290) renders the real `summary.json` and `classes.json` on pull requests from `ubuntu-latest`. Keeping `latest/` committed keeps that job on a hosted runner, which also means a pull request from a fork never runs on the cluster. `data/supplemental/` stays for the same reason (`score-configiq.yml` and the nightly's classes step read it).
- **Snapshots move out of git.** New snapshots go only to `/store/site/archive/` and the views. Existing ones are copied into `archive/` once at cutover and then removed from the tree (they remain in history).

This stops most of the `.git` growth: an IX-only night still rewrites `latest/summary.json`, but snapshots, the bulk of `data/` (250 MB today), no longer accumulate in the tree.

### 5.5 Consequences

- **Every job that reads `/store` runs on the namespace's runner set; no other job does** (the placement rule in section 3).
- **Backup (4.4) is required**: `site/archive/` is now the only complete copy of the snapshot history.
- **Losing the cluster means losing publishing, not the site or front-end deploys.** Pages keeps serving the last deployed bundle. A push to `web/**` still builds and deploys on `ubuntu-latest` while the cluster, the PVC or the ARC listener is down, with the data of the last promoted night, because `pages:build` reads the `site-view` artifact and never `/store`. That holds for 14 days (the artifact's retention); after that, `pages:build` refuses through its existing guards rather than deploy a site without history, and `retention-days` can be raised if longer outages are expected. Git still holds `latest/` and `state/`, and the `schedule` fallback still fires, so a fallback run on `ubuntu-latest` can publish a live view (without history) until the store is restored from backup.

### 5.6 Optional internal view

An `nginxinc/nginx-unprivileged` Deployment serving the built SPA and `/store/site/current` read-only behind a Route would give people on the IBM network fresh data right after a night, plus a place to browse the kept upstream data and the full archive while debugging. It needs the `services` quota raised by 1, and it supplements Pages rather than replacing it. It shows what Pages shows, a night earlier: `current` changes only through `promote` or `rollback.yml`, and both upload the same view for Pages (4.5), so nobody should flip `current` by hand.

## 6. Alternatives considered

- **Native CronJob (or Tekton) running a container image.** Cleanest k8s-wise and no GitHub runner registration, but it reimplements the workflow's dispatch, dry-run, preview and publish logic, needs its own push credentials and log retention, and drops the Actions UI the team uses to watch runs. Worth it only if the goal is to leave GitHub Actions entirely.
- **`minRunners: 1` to avoid a cold pod.** Does not help the late start, which happens before a runner is requested (3.3), and reserves 16 CPU / 32 Gi all day to save a few minutes.
- **`publish` on the ARC set.** Simpler wiring (no artifact hop), but puts `PUBLISH_PAT` on the cluster (5.3).
- **`pages:build` on the ARC set, reading `/store/site/current`** (revision 2). No artifact hop, but every front-end deploy then needs the cluster, the PVC and the ARC listener up.
- **A hosted `pages:build` fallback built from git's `data/latest/`.** Keeps deploys independent, but `index.json` and the snapshots are no longer in git, so the site would lose the run picker and A/B compare, and `pages.yml`'s own guard refuses a build with no snapshot. The `site-view` artifact keeps the full view.
- **Bigger `actions/cache`.** The 10 GB limit, the save-only-on-success rule and the 7-day eviction make it a cache, not an archive; it cannot keep expired upstream data.
- **Commit frozen points to a git branch** (the old `ix-store` idea). Rejected earlier for size; a PVC avoids it.
- **Reuse frozen points across nights** (revisions 1 to 4: a `points/` store and a prior manifest). Fewer bytes to read each night, but a frozen entry holds the build's distance against that night's vLLM ref, recipe checkpoints and reasons, so a reused entry would be scored stale after a BLIS release or a code change. Keeping raw responses (4.2 item 1) costs a re-freeze from local bytes instead.

## 7. Rollout

1. Ask the cluster admin to raise `persistentvolumeclaims` to at least 1 (2 if backup uses a PVC), and `services` by 1 only if the internal view (5.6) is wanted.
2. Create PVC `ix-store` (RWX, `ibm-spectrum-scale-fileset`, 100 Gi). Build and push the runner image.
3. Install the `blis-dashboard-nightly` scale set registered to this repository; run an egress smoke job on it.
4. Land the code changes in 4.2 behind flags, defaulting to today's behavior, with tests for: a pod killed mid-night leaves `current` unchanged; `rmtree` in staging leaves `archive/` intact; a rewritten file in staging leaves `current` intact; a repeated IX-only delta is idempotent; `promote` is idempotent; a `promote` killed before the flip (and one killed before the upload) is finished by the next `run-night`; a night that fails before `promote` leaves its downloads for the next one; a kept listing, run, log archive and server log are used after upstream drops them, and a running run's archive is not kept; under a hold, `promote` does nothing; `rollback.yml` leaves Pages, git's `data/latest/` and `current` on the same view; a superseded snapshot id is absent from every view, present in `archive/`, and refused on a second archive.
5. Deploy `nightly-trigger` with `dry_run: true` in its dispatch payload for a few nights; log the request time against each run's `createdAt`. Turn on `nightly-watchdog.yml` at the same time, and suspend the CronJob for one night to see it open the issue. Expect the first night to be cold (it fills the store); the second should show `pull: reuse N frozen` with N close to the window and a much shorter run.
6. Switch `run-night` and `promote` to the ARC set, switch `pages:build`'s data source from the committed `data/` to the `site-view` artifact (it stays on `ubuntu-latest`), drop `dry_run`, and move `schedule` to the 12:43 UTC fallback with the skip in `resolve`. Keep the `ubuntu-latest` path behind a dispatch input for a few weeks.
7. Add the nightly incremental and weekly full backup CronJobs (4.4) and confirm a restore works from each. Rehearse `rollback.yml` once on a good view, then release the hold.
8. Copy the committed snapshots into `/store/site/archive/snapshots/`, build the first view from them, and once one night deploys correctly, remove `data/snapshots/` from the tree.
