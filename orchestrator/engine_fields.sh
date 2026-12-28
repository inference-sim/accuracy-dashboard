#!/usr/bin/env bash
# Copy an engine's field list out of an inference-sim checkout, however the release stores it.
#
#   engine_fields.sh <sim-checkout> <engine> <dest>
#
# Writes <sim-checkout>/engines/<engine>/fields.json to <dest>. Since inference-sim#3218 a release commits
# fields.json.gz (gzip of the same bytes) in its place; an older tag commits the plain file. Exits non-zero,
# naming both paths, when the checkout has neither.
set -euo pipefail

[ "$#" -eq 3 ] || { echo "usage: engine_fields.sh <sim-checkout> <engine> <dest>" >&2; exit 2; }
src="$1/engines/$2/fields.json"
if [ -f "$src.gz" ]; then
  gzip -dc -- "$src.gz" > "$3"
elif [ -f "$src" ]; then
  cp -- "$src" "$3"
else
  echo "engine_fields.sh: neither $src nor $src.gz exists" >&2
  exit 1
fi
