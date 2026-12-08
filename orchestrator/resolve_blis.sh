#!/usr/bin/env bash
# Resolve the simulator releases a night scores (COV-9; Discussion #15, "How the triggers are
# detected"). Every stable inference-sim release, in the order they were tagged, from the first
# one scored on graded points (stack.py FIRST_GRADED_RELEASE) on, that state/scored-releases.json
# does not list, is scored once, oldest first. The list is append-only and does not depend on which
# snapshots are retained. When every such release has
# its scores, the night scores the newest stable release's IX-only delta (a new point id), as
# before. There is no IX_TAG to resolve: the InferenceX data is pulled live from the API.
#
# One release is scored per run, so that each is published before the next begins: a failure in
# release N+1 leaves release N published and listed, and the next run starts at N+1 (COV-9). The
# workflow dispatches itself again while more remain.
#
# Emits key=value to $GITHUB_OUTPUT (or stdout when run locally):
#   blis_tags  the release to score in this run: the oldest unscored one, else the newest (never empty)
#   blis_tag   the newest stable inference-sim release (never main, never a pre-release)
#   more       true when releases remain after the one in blis_tags
#   configiq   true when this run scores the newest stable release for the first time (its release night), so the
#              configiq anchor units are scored with the same build; false on an earlier release of a backlog and on
#              an IX-only night (nothing unscored), which never rescore configiq. A rescore of the newest release sets it too.
#   rescore    true when the night ignores last night's state and rescores the whole window: RESCORE_WINDOW=true (the
#              rescore_window input), or state/last-run-api.json names another snapshot than git's data/latest/summary.json.
#              After a rollback (rollback.yml, discussion #207 4.5) git's data/ is the restored view's while the state is
#              still the rolled-back night's, so every night rescores until one publishes, even if release's dispatch never
#              ran. git's configiq pair (supplemental/, kept through a rollback) may be the rolled-back build's, so a rescore
#              of the newest release rescores configiq as well.
set -euo pipefail

out="${GITHUB_OUTPUT:-/dev/stdout}"
here="$(cd "$(dirname "$0")" && pwd)"
tags="$(mktemp)"
trap 'rm -f "$tags"' EXIT

# Stable releases in the order they were tagged: gh lists newest first, so reverse it.
gh release list --repo inference-sim/inference-sim --exclude-drafts --exclude-pre-releases \
  -L 1000 --json tagName,createdAt -q 'sort_by(.createdAt) | .[].tagName' > "$tags"
NEWEST=$(tail -n 1 "$tags")
if [[ -z "${NEWEST}" ]]; then
  echo "FATAL: could not resolve a stable BLIS release tag" >&2
  exit 1
fi

UNSCORED=$(python3 "$here/ingest/stack.py" --tags "$tags" --scored "$here/../state/scored-releases.json" | tr '\n' ' ' | sed 's/ *$//')
if [[ -n "$UNSCORED" ]]; then
  TONIGHT="${UNSCORED%% *}"
  if [[ "$UNSCORED" == *" "* ]]; then MORE=true; else MORE=false; fi
  if [[ "$TONIGHT" == "$NEWEST" ]]; then CONFIGIQ=true; else CONFIGIQ=false; fi
else
  TONIGHT="$NEWEST"
  MORE=false
  CONFIGIQ=false
fi

STALE=$(python3 -I -c '
import json, sys
def sid(path):
    try:
        return json.load(open(path)).get("snapshot_id")
    except (OSError, ValueError, AttributeError):
        return None
state, live = sid(sys.argv[1]), sid(sys.argv[2])
print("true" if state and live and state != live else "false")
' "$here/../state/last-run-api.json" "$here/../data/latest/summary.json")
if [[ "${RESCORE_WINDOW:-false}" == true || "$STALE" == true ]]; then RESCORE=true; else RESCORE=false; fi
if [[ "$RESCORE" == true && "$TONIGHT" == "$NEWEST" ]]; then CONFIGIQ=true; fi

echo "blis_tags=${TONIGHT}" | tee -a "$out"
echo "blis_tag=${NEWEST}" | tee -a "$out"
echo "more=${MORE}" | tee -a "$out"
echo "configiq=${CONFIGIQ}" | tee -a "$out"
echo "rescore=${RESCORE}" | tee -a "$out"
echo "resolved BLIS: score ${TONIGHT} (newest stable ${NEWEST}; more after it: ${MORE}; configiq: ${CONFIGIQ}; rescore: ${RESCORE}; state stale: ${STALE})" >&2
