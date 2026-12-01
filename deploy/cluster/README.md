# Running the nightly's `run-night` job on the cluster

How to run `api-nightly.yml`'s `run-night` job on the `blis` OpenShift namespace with a persistent store, as discussion #207 designs. This is the first step of that design: only `run-night` moves. `resolve`, `publish` and Pages stay on `ubuntu-latest`, and the night still publishes through git as today. The store keeps what GitHub and the InferenceX API expire (artifact zips and listings, run commits, job-log archives, API server logs), so a night downloads only what it has never seen and keeps data upstream deletes. It also keeps the AgentX corpora, the replay parse cache and the database-dump extract, each checked against its pinned hash before it is reused.

| File | What it is |
|---|---|
| `store-pvc.yaml` | The store: PVC `ix-store`, 100 Gi, ReadWriteMany, `ibm-spectrum-scale-fileset`. |
| `runner-values.yaml` | Helm values for the `blis-dashboard-nightly` runner scale set: one runner, registered to this repository, `/store` mounted, Go and `zstd` in the tool cache. |

Nothing here holds a credential. The one secret is created by hand (step 2).

## Before you start

- `oc` logged in to the cluster, project `blis`, and `helm` 3.
- The ARC controller running in `blis`. inference-sim's CI already installs it (release `arc-blis`, chart `gha-runner-scale-set-controller`, watching only `blis`); see step 3 of [inference-sim's `k8s/ci/README.md`](https://github.com/inference-sim/inference-sim/blob/main/k8s/ci/README.md#setup). `runner-values.yaml` points at its service account, `arc-blis-gha-rs-controller`. Check with `helm status arc-blis -n blis` (STATUS deployed).
- The namespace quota must allow a PVC. Today `persistentvolumeclaims` is `0`; ask the cluster admin to raise it to at least 1. Check with `oc get resourcequota blis-ci -o jsonpath='{.spec.hard.persistentvolumeclaims}'`.
- Admin on `inference-sim/accuracy-dashboard`, to create the registration token and set repository variables.

## Install

1. **Create the store.**

   ```sh
   oc apply -f deploy/cluster/store-pvc.yaml
   oc get pvc ix-store    # STATUS Bound
   ```

2. **Create the registration secret.** Make a fine-grained PAT with repository access to `inference-sim/accuracy-dashboard` only and the permission **Administration: Read and write** (GitHub requires that to register self-hosted runners). Store it under the key `github_token`:

   ```sh
   oc create secret generic blis-dashboard-nightly-github --from-literal=github_token=<token>
   ```

3. **Install the runner scale set** with the controller's chart version (0.15.1):

   ```sh
   helm install blis-dashboard-nightly \
     oci://ghcr.io/actions/actions-runner-controller-charts/gha-runner-scale-set --version 0.15.1 \
     -n blis -f deploy/cluster/runner-values.yaml
   oc adm policy add-scc-to-user nonroot-v2 -z blis-dashboard-nightly-gha-rs-no-permission -n blis
   oc get autoscalingrunnerset blis-dashboard-nightly    # PHASE Running
   ```

   The `oc adm policy` line lets the runner run as uid 1001, as inference-sim does for its own sets.

   The set should now appear under the repository's Settings > Actions > Runners, with no runner until a job asks for one.

4. **Check a runner pod once** before moving the night: dispatch any workflow job with `runs-on: blis-dashboard-nightly` from a scratch branch, or watch the first night (step 5). The `zstd` init container prints `zstd --version`; `oc logs <pod> -c zstd` shows it. A failure there (no route to `archive.ubuntu.com`, or a hash mismatch) stops the pod before the job starts.

5. **Move `run-night`.** In the repository's Settings > Secrets and variables > Actions > Variables, set:

   | Variable | Value | Unset |
   |---|---|---|
   | `NIGHTLY_RUNNER` | `blis-dashboard-nightly` | `ubuntu-latest` |
   | `NIGHTLY_STORE` | `/store` | no store |
   | `NIGHTLY_DOWNLOAD_WORKERS` | `8` | `4`: the pull held one artifact zip per worker in memory and was OOM-killed on the 16 GB hosted runner at 8; the pod has 48 Gi |
   | `NIGHTLY_DUMP_WORKERS` | `12` | `2`: the dump lane is CPU-bound, and the pod has 16 CPUs |

   Then dispatch `api-nightly.yml` with `dry_run: true`. The first night with a store is cold and fills it. The second should log far fewer downloads (`pull: freezing N points` finishes much faster) and run-night's store should hold `artifacts/`, `listings/`, `runs/`, `joblogs/` and `server-logs/`:

   ```sh
   oc rsh <runner pod> find /store -maxdepth 1 -mindepth 1 -exec du -sh {} +
   ```

   Once a dry run is good, drop `dry_run` and let the schedule run.

## Upgrading

Edit `runner-values.yaml` and run `helm upgrade blis-dashboard-nightly <same chart and version> -n blis -f deploy/cluster/runner-values.yaml`. A runner already running a job finishes it on the old template. When `harness/harness.pin` moves `GO_VERSION`, move the `go-toolchain` image to the matching `golang:<version>-bookworm` digest; `orchestrator/test_cluster_deploy.py` fails until they match. `setup-python` is not seeded: it downloads Python 3.13 on every night, which inference-sim's cluster runners found slow on the cluster's egress (inference-sim#2752), so check that step's time on the first night.

## Rolling back to GitHub-hosted runners

Delete the `NIGHTLY_*` repository variables. The next night runs on `ubuntu-latest` with the `actions/cache` artifact cache, exactly as before this change; nothing in git depends on the store. The PVC can stay (it keeps the data for a later return) or be removed with `helm uninstall blis-dashboard-nightly -n blis` and `oc delete pvc ix-store`, which deletes the kept data for good.

## What the store does not cover yet

The store keeps raw upstream responses, not frozen points: every night still freezes the points it scores again (the log still says `pull: reuse 0 frozen`), but from local bytes, so the cost left is CPU rather than downloads. A frozen entry holds fields derived from that night's vLLM ref and code (the build's commit distance, recipe checkpoints, reasons), so reusing entries across a BLIS release would score against stale fields; discussion #207, revision 5.

The rest of discussion #207 comes later: staging views and `promote`, publishing snapshots from the store instead of git, the `nightly-trigger` CronJob and watchdog, rollback, and backup. Until the backup lands, the store is a cache plus the only copy of data upstream has deleted, so losing the PVC loses that data but nothing the site needs.
