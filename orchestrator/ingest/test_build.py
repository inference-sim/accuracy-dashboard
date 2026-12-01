"""Tests for build resolution and the distance gate (orchestrator/ingest/build.py).

Run: python3 orchestrator/ingest/test_build.py
"""
import json
import tempfile
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build as b  # noqa: E402
import clients  # noqa: E402

MAIN_BASE = "3d5f4d4c" + "0" * 32          # VLLM_REF's branch point on main
ON_MAIN = "ac9126e58aa7bbab1856ba6593ba4d5003fea516"
OLDER = "cd10ed6f9f6b37a8ace9cf380007e66fe12ec0c3"
FAR = "aaaa" * 10
FORK = "8b00f4123" + "f" * 31          # a branch build: on vLLM, but off main
RELEASE_BRANCH = "db9527a46873454610df6dbedf79a36d6bf1a7f6"   # the v0.31.0 tag itself
DIGEST = "sha256:" + "9" * 64


class FakeRegistry:
    def __init__(self, labels):
        self.labels = labels            # (repository, reference) -> label
        self.calls = []

    def revision_label(self, repository, reference):
        self.calls.append((repository, reference))
        return self.labels.get((repository, reference))


class FakeGitHub:
    """A small model of vLLM's history. ON_MAIN / OLDER / FAR are on main at the given signed
    distance from MAIN_BASE. RELEASE_BRANCH (the v0.31.0 tag) sits 27 commits up a release branch
    cut at MAIN_BASE; FORK sits on a branch cut 16 commits after MAIN_BASE. Neither is on main,
    yet both are strictly "ahead" of MAIN_BASE, which is the case a naive check gets wrong."""
    ON = {ON_MAIN: 207, OLDER: -738, FAR: 2001, MAIN_BASE: 0}
    BRANCHED = {RELEASE_BRANCH: (MAIN_BASE, 27), FORK: ("f0" * 20, 5)}   # sha -> (cut point, commits up)
    CUT_DISTANCE = {MAIN_BASE: 0, "f0" * 20: 16}

    def __init__(self):
        self.resolved, self.compares, self.merge_bases, self.tag_checks = [], [], [], []
        self.tag_commits = []

    def resolve_commit(self, repo, sha):
        self.resolved.append(sha)
        hits = [c for c in (*self.ON, *self.BRANCHED) if c.startswith(sha)]
        return hits[0] if len(hits) == 1 else None

    def _pos(self, sha):
        if sha in self.ON:
            return self.ON[sha]
        return self.CUT_DISTANCE[sha]

    def compare(self, repo, base, head):
        self.compares.append((base, head))
        if head == "main":   # is base contained in main?
            return ("ahead", 1, 0) if base in self.ON else ("diverged", 1, 1)
        assert base == MAIN_BASE and head in (*self.ON, *self.CUT_DISTANCE), (base, head)
        d = self._pos(head)
        return ("ahead", d, 0) if d > 0 else ("behind", 0, -d) if d < 0 else ("identical", 0, 0)

    def merge_base(self, repo, a, b_):
        self.merge_bases.append(a)
        return self.BRANCHED[a][0] if a in self.BRANCHED else MAIN_BASE

    def is_on_release_tag(self, repo, sha):
        self.tag_checks.append(sha)
        return sha == RELEASE_BRANCH

    def tag_commit(self, repo, tag):
        self.tag_commits.append(tag)
        return {"v0.31.0": RELEASE_BRANCH}.get(tag)


def _resolver(labels=None):
    return b.Resolver(registry=FakeRegistry(labels or {}), github=FakeGitHub())


def _log(sha_part, suffix=""):
    return f"INFO … Initializing a V1 LLM engine (v0.30.1rc1.dev493+g{sha_part}{suffix}) with config: …"


# ------------------------------------------------------------------ parsing

def test_parse_image_splits_repository_tag_and_digest():
    img = b.parse_image("vllm/vllm-openai:nightly-ac9126e58aa7@" + DIGEST)
    assert (img.repository, img.tag, img.digest) == ("vllm/vllm-openai", "nightly-ac9126e58aa7", DIGEST)
    assert img.reference == DIGEST
    assert b.parse_image("vllm/vllm-openai:v0.31.0").reference == "v0.31.0"
    assert b.parse_image("vllm/vllm-openai").tag is None
    assert b.parse_image("") is None
    assert b.parse_image("vllm/vllm-openai:x@sha256:short") is None


def test_parse_image_keeps_a_registry_port_in_the_repository():
    img = b.parse_image("registry.example:5000/vllm/vllm-openai")
    assert (img.repository, img.tag) == ("registry.example:5000/vllm/vllm-openai", None)


def test_banner_sha_reads_the_engine_line_and_its_build_tree_suffix():
    assert b.banner_sha(_log("ac9126e58")) == ("ok", "ac9126e58", False)
    assert b.banner_sha(_log("49cb2bbf7", ".d20261016")) == ("ok", "49cb2bbf7", True)
    assert b.banner_sha("transformers version 4.57.0+g1234567") == (b.BANNER_NONE, None, False)
    assert b.banner_sha(None) == (b.BANNER_NONE, None, False)


def test_banner_sha_reports_ranks_that_disagree():
    assert b.banner_sha(_log("ac9126e58") + "\n" + _log("ac9126e58")) == ("ok", "ac9126e58", False)
    assert b.banner_sha(_log("ac9126e58") + "\n" + _log("cd10ed6f9"))[0] == b.BANNER_CONFLICT


def test_tag_sha_takes_the_trailing_hex_run():
    assert b.tag_sha("nightly-" + ON_MAIN) == ON_MAIN
    assert b.tag_sha("nightly-dev-x86_64-cu130-ac9126e58aa7") == "ac9126e58aa7"
    assert b.tag_sha("cu134-nightly-x86_64-dev-20261019-mk") is None
    assert b.tag_sha("v0.31.0") is None
    assert b.tag_sha("kimi-k3") is None


# ------------------------------------------------------------------ the gate
# A build never refuses a point: `why` is None for the build BLIS models (exact), else why
# the point is estimated.

def test_non_official_images_are_custom_builds():
    for image in ("vllm/vllm-openai-dev:nightly-" + ON_MAIN, "lmsysorg/sglang:v0.5.9", "", None,
                  "us-central1-docker.pkg.dev/x/torchtpu-vllm/torchtpu-vllm-prod:sa-oct-01"):
        assert _resolver().resolve(image).why == "custom_build", image


def test_label_by_digest_wins_and_is_recorded_as_image_label():
    r = _resolver({("vllm/vllm-openai", DIGEST): ON_MAIN})
    got = r.resolve("vllm/vllm-openai:nightly-dev-x86_64-cu130-ac9126e58aa7@" + DIGEST)
    assert got.why is None and got.commit == ON_MAIN and got.source == "image_label" and got.distance == 207


def test_label_read_by_tag_is_recorded_as_label_by_tag():
    tag = "cu134-nightly-x86_64-dev-20261019-mk"
    got = _resolver({("vllm/vllm-openai", tag): ON_MAIN}).resolve(f"vllm/vllm-openai:{tag}")
    assert (got.source, got.commit, got.why) == ("label_by_tag", ON_MAIN, None)


def test_unknown_label_falls_through_to_the_banner():
    tag = "nightly-dev-x86_64-cu13.0.1-zzzz"
    r = _resolver({("vllm/vllm-openai", tag): "unknown"})
    got = r.resolve(f"vllm/vllm-openai:{tag}", server_log=_log("cd10ed6f9"))
    assert (got.source, got.commit, got.distance, got.why) == ("server_log_banner", OLDER, -738, None)


def test_missing_label_and_banner_fall_through_to_the_tag_sha():
    got = _resolver().resolve("vllm/vllm-openai:nightly-" + OLDER)
    assert (got.source, got.commit, got.distance) == ("image_tag", OLDER, -738)


def test_build_tree_suffix_is_accepted_when_the_label_agrees():
    tag = "cu134-nightly-x86_64-dev-20261019-mk"
    got = _resolver({("vllm/vllm-openai", tag): ON_MAIN}).resolve(
        f"vllm/vllm-openai:{tag}", server_log=_log("ac9126e58", ".d20261016"))
    assert got.why is None and got.commit == ON_MAIN


def test_build_tree_suffix_without_a_confirming_label_is_unresolvable():
    for labels in ({}, {("vllm/vllm-openai", "t"): "unknown"}):
        got = _resolver(labels).resolve("vllm/vllm-openai:t", server_log=_log("ac9126e58", ".d20261016"))
        assert got.why == "commit_unresolvable", labels


def test_banners_that_disagree_across_ranks_conflict_even_with_a_label():
    log = _log("ac9126e58") + "\n" + _log("cd10ed6f9")
    got = _resolver({("vllm/vllm-openai", "t"): ON_MAIN}).resolve("vllm/vllm-openai:t", server_log=log)
    assert got.why == "commit_conflict"


def test_a_banner_commit_unknown_to_vllm_conflicts_with_the_label():
    # A patched local build: the label says ON_MAIN, the banner names a commit vLLM doesn't have.
    got = _resolver({("vllm/vllm-openai", "t"): ON_MAIN}).resolve("vllm/vllm-openai:t", server_log=_log("1234567"))
    assert got.why == "commit_conflict"


def test_a_tag_ending_in_a_date_is_not_mistaken_for_a_commit():
    got = _resolver().resolve("vllm/vllm-openai:nightly-20261019", server_log=_log("cd10ed6f9"))
    assert (got.source, got.commit, got.why) == ("server_log_banner", OLDER, None)


def test_sources_naming_different_commits_conflict():
    got = _resolver({("vllm/vllm-openai", "nightly-x"): ON_MAIN}).resolve(
        "vllm/vllm-openai:nightly-x", server_log=_log("cd10ed6f9"))
    assert got.why == "commit_conflict" and got.commit is None


def test_a_commit_vllm_does_not_have_is_a_custom_build():
    # PR #32 review: a fork's commit (GitHub answers 422 for it in vllm-project/vllm) was labelled
    # commit_unresolvable. The log named a commit; it just isn't vLLM's, so the build is custom.
    got = _resolver({("vllm/vllm-openai", "nightly-dev-x86_64-cu13.0.1-20ebb28"): "unknown"}).resolve(
        "vllm/vllm-openai:nightly-dev-x86_64-cu13.0.1-20ebb28", server_log=_log("1234567"))
    assert got.why == "custom_build" and got.distance is None


def test_no_commit_named_anywhere_is_unresolvable():
    got = _resolver({("vllm/vllm-openai", "nightly-dev"): "unknown"}).resolve("vllm/vllm-openai:nightly-dev")
    assert got.why == "commit_unresolvable" and got.distance is None


def test_a_full_sha_label_that_github_expands_differently_is_rejected():
    class Liar(FakeGitHub):
        def resolve_commit(self, repo, sha):
            return OLDER
    r = b.Resolver(registry=FakeRegistry({("vllm/vllm-openai", "t"): ON_MAIN}), github=Liar())
    assert r.resolve("vllm/vllm-openai:t").why == "commit_unresolvable"


def test_off_main_commit_is_a_custom_build():
    got = _resolver().resolve("vllm/vllm-openai:vllm-minimax-m3-perf-x86_64-13.0.1-8b00f41",
                              server_log=_log("8b00f4123"))
    assert got.why == "custom_build" and got.commit == FORK and got.distance is None


def test_release_branch_commit_is_measured_from_its_branch_point():
    # The v0.31.0 tag is 27 commits up its release branch; its distance is 0, not +27.
    got = _resolver({("vllm/vllm-openai", "v0.31.0"): RELEASE_BRANCH}).resolve("vllm/vllm-openai:v0.31.0")
    assert got.why is None and got.commit == RELEASE_BRANCH and got.distance == 0


def test_branch_cut_after_the_reference_is_still_a_custom_build():
    # Strictly "ahead" of the branch point, but not on main and not on a release tag.
    got = _resolver().resolve("vllm/vllm-openai:x", server_log=_log("8b00f4123"))
    assert got.why == "custom_build" and got.distance is None


def test_distance_limit_is_inclusive_and_symmetric():
    r = b.Resolver(registry=FakeRegistry({}), github=FakeGitHub(), max_distance=738)
    assert r.resolve("vllm/vllm-openai:nightly-" + OLDER).why is None          # -738: at the limit
    r = b.Resolver(registry=FakeRegistry({}), github=FakeGitHub(), max_distance=737)
    assert r.resolve("vllm/vllm-openai:nightly-" + OLDER).why == "outside_distance"
    got = _resolver().resolve("vllm/vllm-openai:nightly-" + FAR)                   # +2001 > 2000
    assert got.why == "outside_distance" and got.distance == 2001 and got.commit == FAR


def test_a_release_image_with_no_label_or_banner_sha_takes_vllms_release_tag():
    # e.g. vllm/vllm-openai-rocm:v0.22.0: no OCI label, and a release banner prints no +g<sha>.
    got = _resolver().resolve("vllm/vllm-openai-rocm:v0.31.0", server_log="… V1 LLM engine (v0.31.0) with config: …")
    assert (got.source, got.commit, got.distance, got.why) == ("release_tag", RELEASE_BRANCH, 0, None)
    got = _resolver().resolve("vllm/vllm-openai-rocm:v0.31.0")          # no log at all
    assert got.source == "release_tag" and got.why is None


def test_a_release_image_whose_banner_prints_another_version_conflicts():
    got = _resolver().resolve("vllm/vllm-openai-rocm:v0.31.0", server_log="… V1 LLM engine (v0.30.0) with config: …")
    assert got.why == "commit_conflict" and got.commit is None


def test_a_release_tag_vllm_doesnt_have_is_unresolvable():
    assert _resolver().resolve("vllm/vllm-openai:v9.9.9").why == "commit_unresolvable"


def test_rocm_images_are_official():
    got = _resolver().resolve("vllm/vllm-openai-rocm:nightly-rocm100-" + ON_MAIN)
    assert got.why is None and got.distance == 207


def test_lookups_are_cached_per_image_and_per_commit():
    tag = "vllm-minimax-m3-perf-x86_64-13.0.1-8b00f41"
    r = _resolver({("vllm/vllm-openai", "nightly-" + OLDER): OLDER})
    for _ in range(5):                                    # five concurrency points, two images
        r.resolve("vllm/vllm-openai:nightly-" + OLDER)
        r.resolve(f"vllm/vllm-openai:{tag}", server_log=_log("8b00f4123"))
    assert r.registry.calls == [("vllm/vllm-openai", "nightly-" + OLDER), ("vllm/vllm-openai", tag)]
    assert sorted(set(r.github.resolved)) == sorted(r.github.resolved)       # each SHA expanded once
    assert r.github.tag_checks == [FORK]                                     # off-main check once
    assert len(r.github.compares) == 3      # OLDER: on-main + distance; FORK: on-main only
    assert r.github.merge_bases == ["v0.32.0"]                               # branch point once


def test_a_release_tag_resolves_once_across_points():
    # GitHub #15: a release image's tag -> commit was fetched once per point, and many points share
    # one release image (v0.31.0), so the identical API call fired dozens of times and exhausted the
    # quota. The tag now resolves once per run.
    r = _resolver()
    for _ in range(8):
        got = r.resolve("vllm/vllm-openai:v0.31.0")
        assert got.commit == RELEASE_BRANCH and got.source == "release_tag"
    assert r.github.tag_commits == ["v0.31.0"]                               # one tag lookup, not eight


def test_resolver_caches_hold_under_concurrency():
    # The Resolver is shared across the pull's download-worker pool. Resolving the same release image
    # from many threads must still hit each API exactly once -- a check-then-fetch across a network
    # call would otherwise let several threads miss the cache together and duplicate the request.
    import threading
    r = _resolver()
    barrier = threading.Barrier(12)

    def one():
        barrier.wait()                   # release all threads together to widen the race window
        r.resolve("vllm/vllm-openai:v0.31.0")

    threads = [threading.Thread(target=one) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert r.github.tag_commits == ["v0.31.0"]                               # one lookup despite 12 threads


def test_record_matches_the_fidelity_build_shape():
    got = _resolver().resolve("vllm/vllm-openai:nightly-" + OLDER)
    assert got.record() == {"image": "vllm/vllm-openai:nightly-" + OLDER, "commit": OLDER,
                            "source": "image_tag", "ref": "v0.32.0", "distance": -738, "match": "exact"}
    far = _resolver().resolve("vllm/vllm-openai:nightly-" + FAR).record()
    assert (far["match"], far["why"], far["distance"]) == ("estimated", "outside_distance", 2001)
    custom = _resolver().resolve("lmsysorg/sglang:v0.5.9").record()
    assert custom == {"image": "lmsysorg/sglang:v0.5.9", "commit": None, "source": None, "ref": "v0.32.0",
                      "distance": None, "match": "estimated", "why": "custom_build"}


# ------------------------------------------------------------------ retries

def test_get_json_retries_rate_limits_and_server_errors_then_gives_up_loudly():
    import io
    import urllib.error
    import clients as cl
    calls, slept = [], []

    def err(code, **h):
        return urllib.error.HTTPError("u", code, "x", h, io.BytesIO(b""))
    script = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout):
        calls.append(req.full_url)
        e = script.pop(0)
        if isinstance(e, Exception):
            raise e
        return Resp(e)
    orig = cl.urllib.request.urlopen
    try:
        cl.urllib.request.urlopen = fake_open
        script[:] = [err(503), err(429, **{"Retry-After": "7"}), b'{"ok": 1}']
        assert cl._get_json("https://h/x", {}, sleep=slept.append) == {"ok": 1}
        assert slept == [1, 7]
        script[:] = [err(404)]
        try:
            cl._get_json("https://h/x", {}, sleep=slept.append)
            raise AssertionError("a 404 was retried")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        script[:] = [err(403, **{"x-ratelimit-remaining": "0", "x-ratelimit-reset": "0"})] * 5
        try:
            cl._get_json("https://h/x", {}, retries=4, sleep=slept.append)
            raise AssertionError("a rate limit was swallowed")
        except cl.RateLimited:
            pass
        # an outage that outlasts the retries stops the pull too (PR #32 review)
        script[:] = [err(502)] * 5
        try:
            cl._get_json("https://h/x", {}, retries=4, sleep=slept.append)
            raise AssertionError("a lasting 5xx was swallowed")
        except cl.FetchFailed:
            pass
        script[:] = [urllib.error.URLError("reset")] * 2 + [b"body"]
        assert cl._get_bytes("https://h/x", {}, sleep=slept.append) == b"body"
    finally:
        cl.urllib.request.urlopen = orig


def test_a_far_off_rate_limit_reset_fails_fast_instead_of_idling():
    # GitHub #15: a primary rate limit's x-ratelimit-reset can be ~an hour away. The whole run shares
    # that hourly quota, so sitting through the reset inside one request only idles the runner before
    # the same failure (the failed night waited ~47 min on one request). The total-wait budget gives
    # up once the next back-off would exceed it, rather than honouring a reset the run can't afford.
    import io
    import urllib.error
    import clients as cl
    slept = []
    reset = str(int(cl.time.time()) + 3600)                      # an hour out

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout):
        raise urllib.error.HTTPError("u", 403, "x", {"x-ratelimit-remaining": "0",
                                                     "x-ratelimit-reset": reset}, io.BytesIO(b""))
    orig = cl.urllib.request.urlopen
    try:
        cl.urllib.request.urlopen = fake_open
        try:
            cl._get_bytes("https://h/x", {}, retries=4, sleep=slept.append, max_total_wait=900)
            raise AssertionError("a far-off reset was waited out")
        except cl.RateLimited:
            pass
        assert slept == []                                       # never slept an hour; gave up at once
    finally:
        cl.urllib.request.urlopen = orig


def test_a_truncated_read_is_retried_not_a_fatal_pull_error():
    # Run 40705288624: a GitHub artifact download was truncated (http.client.IncompleteRead), which
    # is not a urllib/OSError subclass, so it slipped the retry net -> one flaky download aborted the
    # whole night. A truncation is transient like a dropped connection: retry it, and only a lasting
    # one raises FetchFailed.
    import http.client
    import io
    import clients as cl
    slept, script = [], []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_open(req, timeout):
        e = script.pop(0)
        if isinstance(e, Exception):
            raise e
        return Resp(e)

    orig = cl.urllib.request.urlopen
    try:
        cl.urllib.request.urlopen = fake_open
        script[:] = [http.client.IncompleteRead(b"partial"), http.client.IncompleteRead(b"partial"),
                     b"whole"]
        assert cl._get_bytes("https://h/x", {}, sleep=slept.append) == b"whole"
        assert slept == [1, 2]                                   # backed off and recovered
        script[:] = [http.client.IncompleteRead(b"partial")] * 5
        try:
            cl._get_bytes("https://h/x", {}, retries=4, sleep=slept.append)
            raise AssertionError("a lasting truncation was swallowed")
        except cl.FetchFailed:
            pass
    finally:
        cl.urllib.request.urlopen = orig


def test_github_compare_is_cached_and_thread_safe():
    # GitHub #15: is_on_release_tag walks compare() over every release tag, and one client is shared
    # across the download-worker pool -- so the same (base, head) comparison must hit the API once,
    # even when many threads ask for it together.
    import io
    import threading
    import clients as cl

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    calls, g = [], cl.GitHubREST(token="t")
    barrier = threading.Barrier(12)

    def fake_open(req, timeout):
        calls.append(req.full_url)
        cl.time.sleep(0.01)                                      # widen the race window
        return Resp(b'{"status": "ahead", "ahead_by": 3, "behind_by": 1}')

    orig = cl.urllib.request.urlopen
    try:
        cl.urllib.request.urlopen = fake_open

        def one():
            barrier.wait()
            assert g.compare("vllm-project/vllm", "base", "head") == ("ahead", 3, 1)

        threads = [threading.Thread(target=one) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(calls) == 1                                   # one HTTP compare despite 12 callers
        g.compare("vllm-project/vllm", "base", "other")          # a new (base, head) does fetch
        assert len(calls) == 2
    finally:
        cl.urllib.request.urlopen = orig


def test_the_inferencex_api_and_artifact_fetches_go_through_the_retries():
    # PR #32 review: http_fetch and the artifact list/download used plain urllib, so a 503 became
    # a per-row pull_error. Now each retries, and a lasting failure raises out of the pull.
    import gzip as gz
    import io
    import urllib.error
    import api
    import artifacts as art
    import clients as cl
    seen = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    state = {"n": 0}

    def fake_open(req, timeout):
        seen.append(req.full_url)
        state["n"] += 1
        if state["n"] % 2:                      # every first try fails
            raise urllib.error.HTTPError(req.full_url, 503, "x", {}, io.BytesIO(b""))
        if "/artifacts?" in req.full_url:
            return Resp(b'{"total_count": 1, "artifacts": [{"id": 7, "name": "a", "created_at": "t", "expired": false}]}')
        return Resp(gz.compress(b'{"ok": true}'))
    orig, orig_sleep = cl.urllib.request.urlopen, cl.time.sleep
    try:
        cl.urllib.request.urlopen = fake_open
        cl.time.sleep = lambda s: None
        assert api.decode(api.http_fetch("https://inferencex.semianalysis.com/api/v1/availability")) == {"ok": True}
        gh = art.GitHubArtifacts("o/r", "tok", tempfile.mkdtemp(), sleep=lambda s: None)
        assert [a.id for a in gh.list("1")] == [7]
        assert len(seen) == 4
    finally:
        cl.urllib.request.urlopen, cl.time.sleep = orig, orig_sleep


# ------------------------------------------------------------------ the registry client

class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return json.dumps(self.body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(handler):
    def urlopen(req, timeout=None):
        url = req.full_url
        auth = req.get_header("Authorization", "")
        status, body = handler(url, auth)
        if status != 200:
            raise urllib.error.HTTPError(url, status, "x", {}, None)
        return _Resp(body)
    return urlopen


def test_registry_refreshes_an_expired_token_and_retries_a_401_once():
    calls = {"token": 0}
    now = [0.0]

    def handler(url, auth):
        if url.startswith("https://auth.docker.io/"):
            calls["token"] += 1
            return 200, {"token": f"t{calls['token']}", "expires_in": 300}
        if auth == "Bearer t1" and "/blobs/" in url:
            return 401, None                                  # t1 rejected mid-run
        if "/manifests/" in url:
            return 200, {"config": {"digest": "sha256:" + "c" * 64}}
        return 200, {"config": {"Labels": {"org.opencontainers.image.revision": ON_MAIN}}}

    orig = clients.urllib.request.urlopen
    clients.urllib.request.urlopen = _fake_urlopen(handler)
    try:
        reg = clients.DockerHubRegistry(clock=lambda: now[0])
        assert reg.revision_label("vllm/vllm-openai", "t") == ON_MAIN
        assert calls["token"] == 2                            # one refresh after the 401
        now[0] = 10_000                                       # far past expiry
        reg.revision_label("vllm/vllm-openai", "t")
        assert calls["token"] == 3
    finally:
        clients.urllib.request.urlopen = orig


def test_registry_token_is_not_sent_on_to_a_redirect_target():
    # Run 46545564877: a config blob redirects to signed S3 storage, which answered 400 to the forwarded registry
    # token on 185 of 1109 points. A real redirect through urllib, on a local server: only the registry sees it.
    import http.server
    import threading
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen[self.path] = self.headers.get("Authorization")
            if self.path == "/blob":
                self.send_response(307)
                self.send_header("Location", "/signed")
                self.end_headers()
                return
            body = b'{"ok": true}'
            self.send_response(400 if self.headers.get("Authorization") else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/blob"
        got = clients._get_json(url, {"Accept": "x"}, unredirected={"Authorization": "Bearer t"}, sleep=lambda s: None)
        assert got == {"ok": True}
        assert seen == {"/blob": "Bearer t", "/signed": None}
    finally:
        srv.shutdown()
        srv.server_close()

    def handler(url, auth):        # and the registry client sends its token that way
        if url.startswith("https://auth.docker.io/"):
            return 200, {"token": "t", "expires_in": 300}
        assert auth == "Bearer t", url
        if "/manifests/" in url:
            return 200, {"config": {"digest": "sha256:" + "c" * 64}}
        return 200, {"config": {"Labels": {"org.opencontainers.image.revision": ON_MAIN}}}

    def unredirected_only(req, timeout=None):
        assert "Authorization" not in req.headers, req.full_url
        return inner(req, timeout)
    inner = _fake_urlopen(handler)
    orig = clients.urllib.request.urlopen
    clients.urllib.request.urlopen = unredirected_only
    try:
        assert clients.DockerHubRegistry().revision_label("vllm/vllm-openai", "t") == ON_MAIN
    finally:
        clients.urllib.request.urlopen = orig


def test_registry_treats_404_as_no_label_but_raises_on_other_errors():
    orig, orig_sleep = clients.urllib.request.urlopen, clients.time.sleep
    clients.time.sleep = lambda s: None          # retries are tested above; don't wait here
    try:
        for code, expect_raise in ((404, False), (429, True), (500, True)):
            def handler(url, auth, code=code):
                if url.startswith("https://auth.docker.io/"):
                    return 200, {"token": "t", "expires_in": 300}
                return code, None
            clients.urllib.request.urlopen = _fake_urlopen(handler)
            reg = clients.DockerHubRegistry()
            try:
                got = reg.revision_label("vllm/vllm-openai", "t")
                assert not expect_raise and got is None, code
            except (clients.FetchFailed, clients.RateLimited):
                assert expect_raise, code        # 429 -> RateLimited, 500 -> FetchFailed after retries
    finally:
        clients.urllib.request.urlopen, clients.time.sleep = orig, orig_sleep


def test_a_400_is_read_again_twice_then_raised_with_its_url():
    # Run 45066595905: 185 of a pull's 1110 points froze with "HTTP 400: Bad Request" at random, and the same
    # reads answered afterwards. A read is idempotent, so a 400 is tried twice more; a lasting one still raises.
    import io
    import urllib.error
    import clients as cl
    import cli
    slept, script = [], []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def bad(url="https://h/x"):
        return urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(b""))

    def fake_open(req, timeout):
        e = script.pop(0)
        if isinstance(e, Exception):
            raise e
        return Resp(e)
    orig = cl.urllib.request.urlopen
    try:
        cl.urllib.request.urlopen = fake_open
        script[:] = [bad(), bad(), b"body"]
        assert cl._get_bytes("https://h/x", {}, sleep=slept.append) == b"body"
        assert slept == [1, 2]
        script[:] = [bad(), bad(), bad()]
        try:
            cl._get_bytes("https://h/x", {}, sleep=slept.append)
            raise AssertionError("a lasting 400 was swallowed")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and not script
    finally:
        cl.urllib.request.urlopen = orig
    assert "from https://h/x" in cli._error_text(bad("https://h/x?sig=SECRET"))
    assert "SECRET" not in cli._error_text(bad("https://h/x?sig=SECRET"))
    assert "id=7" in cli._error_text(bad("https://inferencex.semianalysis.com/api/v1/server-log?id=7"))


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
