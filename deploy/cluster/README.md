# Running the nightly's `run-night` job on the cluster

How to run `api-nightly.yml`'s `run-night` job in the `blis-accuracy` OpenShift namespace with a persistent store, as discussion #207 designs. This is the first step of that design: only `run-night` moves. `resolve`, `publish` and Pages stay on `ubuntu-latest`, and the night still publishes through git as today. The store keeps what GitHub and the InferenceX API expire (artifact zips and listings, run commits, job-log archives, API server logs), so a night downloads only what it has never seen and keeps data upstream deletes. It also keeps the AgentX corpora, the replay parse cache and the database-dump extract, each checked against its pinned hash before it is reused.

## The cluster

- **Cluster:** the OpenShift 4.19 cluster (Kubernetes 1.32) that runs inference-sim's CI, whose runner sets are in the `blis` namespace ([inference-sim's `k8s/ci/README.md`](https://github.com/inference-sim/inference-sim/blob/main/k8s/ci/README.md)). Nothing here is installed in `blis`, and nothing here changes what is there.
- **Namespace:** `blis-accuracy`, which holds only the nightly. It already exists; to recreate it, `oc create namespace blis-accuracy`. Its pods run under the `restricted` pod security standard.
- **ARC:** the Actions Runner Controller CRDs are cluster-wide and already installed, from chart 0.15.1. `blis-accuracy` has its own controller, `arc-blis-accuracy`, which watches this namespace alone, so it and inference-sim's `arc-blis` (which watches `blis`) never act on each other's runner sets. Both use chart 0.15.1, the version of the installed CRDs; moving to a newer chart means upgrading the CRDs for both, so do that together with inference-sim.
- **Storage:** class `ibm-spectrum-scale-fileset` (IBM Spectrum Scale CSI), reclaim policy `Delete`.

| File | What it is |
|---|---|
| `namespace.yaml` | The namespace's quota (sized for one runner, the controller, its listener and the store) and the container defaults the controller and listener take. |
| `network.yaml` | Network policies: no ingress; egress only to DNS and public HTTPS/HTTP; the API server for the controller and listener only. |
| `controller-values.yaml` | Helm values for the `arc-blis-accuracy` controller: watches `blis-accuracy` only. |
| `store-pvc.yaml` | The store: PVC `ix-store`, 100 Gi, ReadWriteMany, `ibm-spectrum-scale-fileset`. |
| `runner-values.yaml` | Helm values for the `blis-dashboard-nightly` runner scale set: one runner, registered to this repository, `/store` mounted, Go and `zstd` in the tool cache. |

Nothing here holds a credential. The one secret is created by hand (step 3).

## Before you start

- `oc` logged in to the cluster and `helm` 3. Every command below names `-n blis-accuracy`.
- Admin on `inference-sim/accuracy-dashboard`, to create the registration token and set repository variables.

## Install

1. **Quota and network.**

   ```sh
   oc apply -f deploy/cluster/namespace.yaml -f deploy/cluster/network.yaml
   ```

   `network.yaml` names the cluster's API server addresses for the controller. If they change, take the new ones from `oc get svc,endpoints kubernetes -n default`.

2. **Controller.**

   ```sh
   helm install arc-blis-accuracy -n blis-accuracy --skip-crds -f deploy/cluster/controller-values.yaml \
     oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set-controller --version 0.15.1
   oc get deploy -n blis-accuracy arc-blis-accuracy-gha-rs-controller    # READY 1/1
   ```

3. **Store and registration secret.** Make a fine-grained PAT with repository access to `inference-sim/accuracy-dashboard` only and the permission **Administration: Read and write** (GitHub requires that to register self-hosted runners). Store it under the key `github_token`:

   ```sh
   oc apply -f deploy/cluster/store-pvc.yaml
   oc get pvc -n blis-accuracy ix-store    # STATUS Bound
   oc create secret generic -n blis-accuracy blis-dashboard-nightly-github --from-literal=github_token=<token>
   ```

4. **Runner scale set**, with the controller's chart version:

   ```sh
   helm install blis-dashboard-nightly -n blis-accuracy -f deploy/cluster/runner-values.yaml \
     oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set --version 0.15.1
   oc adm policy add-scc-to-user nonroot-v2 -z blis-dashboard-nightly-gha-rs-no-permission -n blis-accuracy
   oc get autoscalingrunnerset -n blis-accuracy blis-dashboard-nightly    # PHASE Running
   ```

   The `oc adm policy` line lets the runner run as uid 1001, as inference-sim does for its own sets. The set should now appear under the repository's Settings > Actions > Runners, with no runner until a job asks for one.

5. **Check a runner pod once** before moving the night: dispatch any workflow job with `runs-on: blis-dashboard-nightly` from a scratch branch, or watch the first night (step 6). The `zstd` init container prints `zstd --version`; `oc logs -n blis-accuracy <pod> -c zstd` shows it. It downloads from Launchpad, because the cluster's egress does not reach `archive.ubuntu.com`. A failure there (Launchpad unreachable, or a hash mismatch) stops the pod before the job starts.

6. **Move `run-night`.** In the repository's Settings > Secrets and variables > Actions > Variables, set:

   | Variable | Value | Unset |
   |---|---|---|
   | `NIGHTLY_RUNNER` | `blis-dashboard-nightly` | `ubuntu-latest` |
   | `NIGHTLY_STORE` | `/store` | no store |
   | `NIGHTLY_DOWNLOAD_WORKERS` | `8` | `4`: the pull held one artifact zip per worker in memory and was OOM-killed on the 16 GB hosted runner at 8; the pod has 48 Gi |
   | `NIGHTLY_DUMP_WORKERS` | `12` | `2`: the dump lane is CPU-bound, and the pod has 16 CPUs |

   Then dispatch `api-nightly.yml` with `dry_run: true`. The first night with a store is cold and fills it. The second should log far fewer downloads (`pull: freezing N points` finishes much faster) and run-night's store should hold `artifacts/`, `listings/`, `runs/`, `joblogs/` and `server-logs/`:

   ```sh
   oc rsh -n blis-accuracy <runner pod> find /store -maxdepth 1 -mindepth 1 -exec du -sh {} +
   ```

   Once a dry run is good, drop `dry_run` and let the schedule run.

7. **The site is served from the store** (discussion #207, 4.1 to 4.3; issue #214). Every snapshot lives only in `/store/site/archive/snapshots/`; git's `data/` holds the index, latest, supplemental and legacy files. Each night seeds `staging/<run>-<attempt>` from `/store/site/current` (taking `README.md`, `supplemental/` and `legacy/` from git, which can change them by hand), the `validate` job runs promote's checks on it, `publish` runs its gates and commits the rest of `data/` to git, and only then does the `promote` job make it the new current view and upload it as the `site-view` artifact, which `pages.yml` builds from. A night `publish` refuses is never promoted. If `promote` fails after the push, the next night's seed refuses (git's index lists a snapshot the current view lacks) and keeps that staging; rerun the failed `promote`, then the night. A night needs `NIGHTLY_STORE` and `NIGHTLY_RUNNER`; without them run-night stops at its staging step. If a bad `site-view` reaches `pages.yml`, its guards refuse it and the deploy fails, keeping the live site until the next valid night.

## Upgrading

Edit `runner-values.yaml` and run `helm upgrade blis-dashboard-nightly <same chart and version> -n blis-accuracy -f deploy/cluster/runner-values.yaml`; the controller likewise, with `controller-values.yaml` and `--skip-crds`. A runner already running a job finishes it on the old template. When `harness/harness.pin` moves `GO_VERSION`, move the `go-toolchain` image to the matching `golang:<version>-bookworm` digest; `orchestrator/test_cluster_deploy.py` fails until they match. `setup-python` is not seeded: it downloads Python 3.13 on every night, which inference-sim's cluster runners found slow on the cluster's egress (inference-sim#2752), so check that step's time on the first night.

## Rolling back a bad night

A night that published bad data is undone by `rollback.yml` (discussion #207, 4.5), not by flipping `current` by hand: Pages reads the `site-view` artifact and git already holds the night's `data/`, so a flip alone would leave the three disagreeing.

1. **Pick the view.** The store keeps the newest 7 views; each is named by the api-nightly run that promoted it (`ls /store/site/views` from a runner pod).
2. **Roll back:** dispatch `rollback.yml` from `main` with `view` (e.g. `47657966850-1`) and `reason`. It checks the view, writes `/store/site/hold`, flips `current`, uploads the view as a new `site-view`, pushes its `data/` to `main` (keeping git's `README.md`, `supplemental/` and `legacy/`, which are edited by hand) and deploys Pages from exactly that artifact.
3. **While held,** nights still run and pull (each rescores the whole window, since git's state is the rolled-back night's), but `promote` does nothing and `publish` is skipped (the validate job logs a warning naming the hold). A hold that outlasts the `site-view`'s 14 days needs `rollback.yml` rerun with the same view, or a push to `web/**` cannot deploy.
4. **Release** once the cause is fixed: dispatch `rollback.yml` with `release: true`. It drops the views newer than the restored one (their snapshots stay in `archive/`), deletes the hold, and starts `api-nightly.yml` with `rescore_window: true`, which scores the whole window (and configiq, with the newest release, since git kept the rolled-back night's pair) and publishes as usual. Until a night publishes, every night rescores this way on its own (git's `state/last-run-api.json` names another snapshot than its `data/latest/summary.json`), so a canceled or failed rescore is redone by the next night.

A rehearsal restores the current view itself, then releases it: nothing changes but the hold, and no rescore follows, since no view was dropped. If the night that follows a release would freeze a snapshot id the archive already holds with other bytes (a rollback and its release on the bad night's own day), validate refuses it and nothing publishes: the next day's scheduled night rescores again, or dispatch `api-nightly.yml` with `rescore_window: true` then.

## Rolling back to GitHub-hosted runners

The snapshots are only in the store (step 7), so a hosted night has nothing to seed from. To go back, first restore `data/snapshots/` into git (from `/store/site/current/snapshots/`, or from git history before issue #214 removed it) and revert that change, then delete the `NIGHTLY_*` repository variables; the next night runs on `ubuntu-latest` with the `actions/cache` artifact cache. Never delete the PVC while git lacks the snapshots. Once they are back, the PVC can stay (it keeps the data for a later return) or be removed with `helm uninstall blis-dashboard-nightly -n blis-accuracy` and `oc delete pvc -n blis-accuracy ix-store`, which deletes the kept data for good (reclaim policy `Delete`). The controller can be removed with `helm uninstall arc-blis-accuracy -n blis-accuracy` once no runner set is left.

## What the store does not cover yet

The store keeps raw upstream responses, not frozen points: every night still freezes the points it scores again (the log still says `pull: reuse 0 frozen`), but from local bytes, so the cost left is CPU rather than downloads. A frozen entry holds fields derived from that night's vLLM ref and code (the build's commit distance, recipe checkpoints, reasons), so reusing entries across a BLIS release would score against stale fields; discussion #207, revision 5.

The rest of discussion #207 comes later: the `nightly-trigger` CronJob and watchdog, backup, and correcting an archived snapshot (`supersede`). Until the backup lands, the store holds the only live copy of the snapshots (git history keeps those committed before issue #214), so losing the PVC loses every snapshot since then.
