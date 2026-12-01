"""The cluster runner's Helm values (deploy/cluster/) agree with the files they copy from: the Go the go-toolchain init
container seeds is the release harness/harness.pin names (else setup-go downloads Go on every night), and the runner mounts
the store PVC deploy/cluster/store-pvc.yaml creates at the path the README tells NIGHTLY_STORE to name."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy" / "cluster"


def _values() -> dict:
    return yaml.safe_load((DEPLOY / "runner-values.yaml").read_text())


def _init(name: str) -> dict:
    return next(c for c in _values()["template"]["spec"]["initContainers"] if c["name"] == name)


def test_the_seeded_go_is_the_pinned_go():
    pin = re.search(r"^GO_VERSION=(\S+)$", (ROOT / "harness" / "harness.pin").read_text(), re.M).group(1)
    image = _init("go-toolchain")["image"]
    tag = re.fullmatch(r"docker\.io/library/golang:(\S+?)-bookworm@sha256:[0-9a-f]{64}", image)
    assert tag, f"go-toolchain image is not a digest-pinned golang:<version>-bookworm: {image}"
    assert tag.group(1) == pin, f"go-toolchain seeds Go {tag.group(1)}, harness/harness.pin names {pin}"


def test_every_image_is_pinned_by_digest():
    spec = _values()["template"]["spec"]
    for c in spec["initContainers"] + spec["containers"]:
        assert re.search(r"@sha256:[0-9a-f]{64}$", c["image"]), f"{c['name']}: {c['image']} is not pinned by digest"


def test_the_runner_mounts_the_store_pvc_at_slash_store():
    spec = _values()["template"]["spec"]
    pvc = yaml.safe_load((DEPLOY / "store-pvc.yaml").read_text())
    store = next(v for v in spec["volumes"] if v["name"] == "store")
    assert store["persistentVolumeClaim"]["claimName"] == pvc["metadata"]["name"]
    runner = next(c for c in spec["containers"] if c["name"] == "runner")
    assert {"name": "store", "mountPath": "/store"} in runner["volumeMounts"]
    assert "`NIGHTLY_STORE` | `/store`" in (DEPLOY / "README.md").read_text()


def test_one_runner_writes_the_store():
    assert _values()["maxRunners"] == 1


def test_zstd_is_checked_against_a_pinned_hash():
    script = " ".join(_init("zstd")["command"])
    assert re.search(r"[0-9a-f]{64}  /tmp/zstd\.deb\" \| sha256sum -c -", script)
    runner = next(c for c in _values()["template"]["spec"]["containers"] if c["name"] == "runner")
    path = next(e["value"] for e in runner["env"] if e["name"] == "PATH")
    assert path.startswith("/home/runner/_work/_tool/zstd/usr/bin:")
