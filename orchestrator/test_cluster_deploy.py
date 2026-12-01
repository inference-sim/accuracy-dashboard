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


NAMESPACE = "blis-accuracy"


def _docs(name: str) -> list[dict]:
    return [d for d in yaml.safe_load_all((DEPLOY / name).read_text()) if d]


def test_every_manifest_is_in_the_nightly_namespace():
    for name in ("namespace.yaml", "network.yaml", "store-pvc.yaml"):
        for d in _docs(name):
            assert d["metadata"]["namespace"] == NAMESPACE, f"{name}: {d['kind']} {d['metadata']['name']}"
    assert yaml.safe_load((DEPLOY / "controller-values.yaml").read_text())["flags"]["watchSingleNamespace"] == NAMESPACE


def test_the_runner_set_is_managed_by_this_namespaces_controller():
    # The chart names the controller's service account <release>-gha-rs-controller; the README installs release
    # arc-blis-accuracy. A set naming another namespace's controller (arc-blis, in blis) is never picked up here.
    sa = _values()["controllerServiceAccount"]
    assert sa == {"name": "arc-blis-accuracy-gha-rs-controller", "namespace": NAMESPACE}
    assert "helm install arc-blis-accuracy -n blis-accuracy" in (DEPLOY / "README.md").read_text()


def _qty(v) -> float:
    v = str(v)
    for unit, mult in (("Gi", 2 ** 30), ("Mi", 2 ** 20), ("m", 1e-3)):
        if v.endswith(unit):
            return float(v[:-len(unit)]) * mult
    return float(v)


def test_the_quota_holds_the_runner_controller_listener_and_a_rollout():
    quota = next(d for d in _docs("namespace.yaml") if d["kind"] == "ResourceQuota")["spec"]["hard"]
    defaults = next(d for d in _docs("namespace.yaml") if d["kind"] == "LimitRange")["spec"]["limits"][0]
    spec = _values()["template"]["spec"]
    for kind, default in (("requests", defaults["defaultRequest"]), ("limits", defaults["default"])):
        for res in ("cpu", "memory"):
            # A pod counts the larger of its biggest init container and the sum of its containers; the controller,
            # listener and a controller rollout's surge pod take the LimitRange's defaults.
            init = max(_qty(c["resources"][kind][res]) for c in spec["initContainers"])
            runner = max(init, sum(_qty(c["resources"][kind][res]) for c in spec["containers"]))
            need = runner + 3 * _qty(default[res])
            assert need <= _qty(quota[f"{kind}.{res}"]), f"{kind}.{res}: need {need}, quota {quota[f'{kind}.{res}']}"
    assert int(quota["persistentvolumeclaims"]) >= len(_docs("store-pvc.yaml"))
    assert int(quota["pods"]) >= 4
