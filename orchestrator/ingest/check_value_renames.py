"""Hold sglang_settings.VALUE_RENAMES to SGLang's own table of removed choice values.

    python3 orchestrator/ingest/check_value_renames.py --check <SGLang checkout at the commit the table cites>

SGLang's python/sglang/srt/arg_groups/choices.py lists, in REMOVED_CHOICES, each value of a field that a release removed and
what to pass instead. A rename in VALUE_RENAMES must be one of its entries (the field, the old value and the new one), at the
commit the row names, and every entry of the table must be either a row of VALUE_RENAMES or listed in NOT_RENAMES with why it is
not the same implementation. The check fails on a row SGLang does not list, an entry SGLang lists that neither names, and a
NOT_RENAMES entry SGLang no longer lists. The checkout is read as text (ast); SGLang is not imported.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sglang_settings as ss  # noqa: E402

CHOICES = "python/sglang/srt/arg_groups/choices.py"


def removed_choices(source: str) -> dict:
    """{(field, old value): new value} from the module-level REMOVED_CHOICES dict of choices.py's text, following the names its
    values are bound to (a dict literal of strings at module level, or one more dict of them)."""
    tree = ast.parse(source)
    bound = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            bound[n.targets[0].id] = n.value
    node = bound.get("REMOVED_CHOICES")
    if not isinstance(node, ast.Dict):
        raise SystemExit("check_value_renames: choices.py has no REMOVED_CHOICES dict literal")
    out = {}
    for k, v in zip(node.keys, node.values):
        field = ast.literal_eval(k)
        if isinstance(v, ast.Name):
            v = bound[v.id]
        for old, new in ast.literal_eval(v).items():
            out[(field, old)] = new
    return out


def problems(removed: dict, renames=None, not_renames=None) -> list[str]:
    renames = ss.VALUE_RENAMES if renames is None else renames
    not_renames = ss.NOT_RENAMES if not_renames is None else not_renames
    named = {(f, r["from"]): r["to"] for r in renames for f in r["fields"]}
    out = []
    for key, to in sorted(named.items()):
        if removed.get(key) != to:
            out.append(f"VALUE_RENAMES reads {key[0]} {key[1]} as {to}, and SGLang's REMOVED_CHOICES says {removed.get(key)!r}")
        if key in not_renames:
            out.append(f"{key} is both a rename and in NOT_RENAMES")
    for key, to in sorted(removed.items()):
        if key not in named and key not in not_renames:
            out.append(f"SGLang removes {key[0]} {key[1]} (use {to}) and neither VALUE_RENAMES nor NOT_RENAMES says what it is")
    out += [f"NOT_RENAMES lists {key}, which SGLang's REMOVED_CHOICES no longer has" for key in sorted(not_renames) if key not in removed]
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "--check":
        print(__doc__)
        return 2
    root = Path(argv[1])
    commits = {r["source"]["commit"] for r in ss.VALUE_RENAMES}
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    bad = [] if commits == {head} else [f"the checkout is at {head or 'no commit'}, the table cites {sorted(commits)}"]
    bad += problems(removed_choices((root / CHOICES).read_text(encoding="utf-8")))
    for b in bad:
        print("check_value_renames:", b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
