"""Tiny contract tests; never launch a real capacity case or native copula fit."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("complete_capacity", ROOT / "scripts/validation/measure_complete_method_capacity.py")
harness = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(harness)


@pytest.fixture
def captured(tmp_path):
    rng = np.random.default_rng(23)
    arrays = {"prepared": rng.normal(size=(24, 5)) * np.arange(1, 6) + 7,
              "labels": np.arange(24) % 2, "mapping": np.array([3, 1, 5, 7, 9])}
    artifacts = {}
    for key, arr in arrays.items():
        path = tmp_path / f"{key}.npy"
        np.save(path, arr)
        artifacts[key] = dict(file=path.name, sha256=harness.capacity.sha(path),
                              shape=list(arr.shape), dtype=str(arr.dtype),
                              bytes_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    data = dict(status="complete", methods_executed=0, boundary_reached=True, fold=0,
                resolved_initial_state=harness.preparation.settings()["resolved_initial_state"],
                split_sha256="a" * 64, plan_sha256="b" * 64, artifacts=artifacts,
                raw_shape=[36, 12], n_target=2, class_pareto_min_classes=2,
                dataset="tiny_fixture", requested_methods=list(harness.METHODS))
    path = tmp_path / "capture.json"
    path.write_text(json.dumps(data))
    return path, data, arrays


def load(path):
    return harness.load_capture(path, harness.capacity.sha(path))


def result(selected=(0,), values=(1., 0., 0.)):
    scores = dict(enumerate(values))
    return dict(selected_indices=list(selected), scores={i: scores[i] for i in selected},
                group_labels=[0] * len(values), copula_completed_outer_runs=1), scores


def observation(**changes):
    diag = dict(completed_draws=30, requested_draws=30)
    diag.update(changes)
    return dict(status="returned", low_information_diagnostics_=diag)


def envelope():
    return dict(unit="tabnetics-334-test.service", expected_cgroup={
        "cpu.max": "100000 100000", "cpuset.cpus.effective": "2", "memory.max": "4294967296",
        "memory.swap.max": "0", "memory.oom.group": "1", "pids.max": "64"},
        expected_properties=dict(RuntimeMaxUSec="3min", KillMode="control-group", Restart="no", OOMPolicy="kill"))


def test_capture_roundtrip_and_checksum(captured):
    path, data, arrays = captured
    found, loaded = load(path)
    assert found == data
    for key in arrays:
        np.testing.assert_array_equal(loaded[key], arrays[key])
    with pytest.raises(ValueError, match="checksum"):
        harness.load_capture(path, "0" * 64)
    (path.parent / "prepared.npy").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="artifact checksum"):
        load(path)


@pytest.mark.parametrize("mutation,match", [
    (lambda d: d.update(methods_executed=1), "boundary"),
    (lambda d: d["resolved_initial_state"].update(parallel_n_jobs=99), "configuration"),
    (lambda d: d["artifacts"]["mapping"].update(file="../mapping.npy"), "sibling"),
    (lambda d: d["artifacts"]["prepared"].update(shape=[1, 5]), "identity"),
    (lambda d: d["artifacts"]["prepared"].update(bytes_sha256="0" * 64), "identity"),
    (lambda d: d.update(n_target=True), "schema"),
    (lambda d: d.update(n_target=6), "schema"),
])
def test_capture_resealed_invalid_schema(captured, mutation, match):
    path, data, _ = captured
    mutation(data)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        load(path)


def test_real_singleton_dispatch_uses_derived_seed(captured, monkeypatch):
    _, capture, arrays = captured
    selector = harness.selector_for("group_sparse_lasso")
    seen = []
    def spy(self, X, y, n_target_features):
        seen.append((self.random_state, X, y, n_target_features))
        return result(values=(1., 0., 0., 0., 0.))
    monkeypatch.setattr(type(selector), "_group_sparse_lasso_selection", spy)
    monkeypatch.setattr(harness, "selector_for", lambda method: selector)
    out = harness.execute(capture, arrays, "group_sparse_lasso")
    assert seen[0][0] == out["method_seed"] == selector._derive_method_seed("group_sparse_lasso")
    assert seen[0][0] != 307
    assert seen[0][1] is arrays["prepared"] and seen[0][2] is arrays["labels"]
    assert seen[0][3] == 2 and selector.random_state == 307
    assert out["selected_original_indices"] == [3]


def test_tiny_real_group_path_standardizes_before_discovery(captured, monkeypatch):
    from tabnetics.feature_selection.methods import group_fs
    _, capture, arrays = captured
    original = group_fs.discover_feature_groups
    seen = []
    def discover(X, **kwargs):
        seen.append(X.copy())
        return original(X, **kwargs)
    monkeypatch.setattr(group_fs, "discover_feature_groups", discover)
    out = harness.execute(capture, arrays, "group_sparse_lasso")
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0].mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(seen[0].std(axis=0), 1, atol=1e-12)
    assert out["score_count"] == 5 and out["finite_scores"]
    assert out["status"] in {"nonzero_support", "zero_support", "empty"}


@pytest.mark.parametrize("selected,values,flag,expected", [
    ((0,), (1., 0., 0.), {}, "nonzero_support"),
    ((0,), (0., 1., 0.), {}, "zero_support"),
    ((), (1., 0., 0.), {}, "empty"),
    ((0,), (1., 0., 0.), {"copula_stabilizer_fallback_used": True}, "fallback"),
    ((0,), (1., 0., 0.), {"copula_outer_budget_exhausted": True}, "partial"),
    ((0,), (1., 0., 0.), {"error": "failure"}, "failed"),
    ((0,), (1., float("nan"), 0.), {}, "failed"),
])
def test_summary_statuses(selected, values, flag, expected):
    detail, scores = result(selected, values)
    detail.update(flag)
    assert harness.summarize((detail, scores), 3, "group_sparse_lasso", [])["status"] == expected


@pytest.mark.parametrize("observations", [[], [observation(completed_draws=29)],
    [observation(requested_draws=1, completed_draws=1)], [observation(time_budget_exhausted=True)],
    [observation(inverse_rosenblatt_failures=1)], [observation(), observation()]])
def test_copula_requires_exact_complete_draws(observations):
    assert harness.summarize(result(), 3, "copula_knockoff", observations)["status"] == "partial"


def test_copula_complete_and_failed_precedence():
    assert harness.summarize(result(), 3, "copula_knockoff", [observation()])["status"] == "nonzero_support"
    detail, scores = result()
    detail.update(error="fit failed", copula_stabilizer_fallback_used=True)
    assert harness.summarize((detail, scores), 3, "copula_knockoff", [])["status"] == "failed"


@pytest.mark.parametrize("bad", [None, ({},), ({}, []), ({"selected_indices": [0, 0]}, {}),
    ({"selected_indices": [3]}, {}), ({"selected_indices": [0.5]}, {}),
    ({}, {0: 1.}), ({}, {}), ({"scores": {0: 99}, "selected_indices": [0]}, {0: 1., 1: 0., 2: 0.}),
    ({}, {0: [1], 1: [0], 2: [0]}), ({}, {"0": 1, 1: 0, 2: 0})])
def test_malformed_summaries_rejected(bad):
    with pytest.raises(ValueError):
        harness.summarize(bad, 3, "group_sparse_lasso", [])


@pytest.mark.parametrize("raises", [False, True])
def test_observer_exact_delegation_and_restoration(monkeypatch, raises):
    from tabnetics.feature_selection import base
    calls, records = [], []
    sentinel = object()
    class Fake:
        low_information_diagnostics_ = {"completed_draws": 30}
        truncation_level_effective_ = 5
        vine_num_threads = 1
        random_state = 17
        M = 30
        def fit(self, *args, **kwargs):
            calls.append((args, kwargs))
            if raises:
                raise RuntimeError("fake failure")
            return sentinel
    monkeypatch.setattr(base, "CopulaKnockoffSelector", Fake)
    X, y = object(), object()
    try:
        with harness.observe_copula(records):
            returned = base.CopulaKnockoffSelector().fit(X, labels=y)
            assert returned is sentinel
    except RuntimeError as exc:
        assert raises and str(exc) == "fake failure"
    assert base.CopulaKnockoffSelector is Fake
    assert calls == [((X,), {"labels": y})]
    assert records[0]["status"] == ("failed" if raises else "returned")
    assert records[0]["M"] == 30 and records[0]["random_state"] == 17


@pytest.fixture
def planned(captured, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "identities", lambda: {"sources": {"fixture": "abc"}})
    path, _, _ = captured
    env = tmp_path / "envelope.json"
    env.write_text(json.dumps(envelope()))
    plan = tmp_path / "plan.json"
    digest = harness.prepare(path, harness.capacity.sha(path), "group_sparse_lasso", plan, env)
    return plan, digest, env


def test_prepare_exclusive(planned, captured):
    plan, _, env = planned
    path, _, _ = captured
    with pytest.raises(FileExistsError):
        harness.prepare(path, harness.capacity.sha(path), "group_sparse_lasso", plan, env)


@pytest.mark.parametrize("failure", [None, RuntimeError("preflight failed"), KeyboardInterrupt("interrupted")])
def test_worker_terminal_accounting(planned, tmp_path, monkeypatch, failure):
    plan, digest, _ = planned
    monkeypatch.setattr(harness.socket, "gethostname", lambda: "public_cpu_host_2")
    def check(_):
        if isinstance(failure, RuntimeError):
            raise failure
        return {"verified": True}
    def execute(*args):
        ledger = json.loads((tmp_path / "output/result.json").read_text())
        assert ledger["status"] == "running" and ledger["returned_cases"] == 0
        assert ledger["external_terminal_accounting_required"]
        if failure:
            raise failure
        return {"status": "zero_support"}
    monkeypatch.setattr(harness, "preflight", check)
    monkeypatch.setattr(harness, "execute", execute)
    output = tmp_path / "output"
    if failure:
        with pytest.raises(type(failure)):
            harness.worker(plan, digest, output)
    else:
        harness.worker(plan, digest, output)
    state = json.loads((output / "result.json").read_text())
    assert state["returned_cases"] == (0 if failure else 1)
    assert state["status"] == ("failed" if failure else "zero_support")
    assert state["requested_cases"] == 1 and state["wall_seconds"] >= 0
    with pytest.raises(FileExistsError):
        harness.worker(plan, digest, output)


@pytest.mark.parametrize("drift", ["host", "checksum", "source", "selector"])
def test_worker_rejects_drift_before_creating_output(planned, tmp_path, monkeypatch, drift):
    plan, digest, _ = planned
    monkeypatch.setattr(harness.socket, "gethostname", lambda: "public_cpu_host_1" if drift == "host" else "public_cpu_host_2")
    if drift == "checksum":
        digest = "0" * 64
    if drift == "source":
        monkeypatch.setattr(harness, "identities", lambda: {})
    if drift == "selector":
        data = json.loads(plan.read_text())
        data["selector"]["random_state"] = 99
        plan.write_text(json.dumps(data))
        digest = harness.capacity.sha(plan)
    output = tmp_path / "output"
    with pytest.raises((ValueError, RuntimeError)):
        harness.worker(plan, digest, output)
    assert not output.exists()


@pytest.mark.parametrize("drift", [None, "cgroup", "unit", "limit", "policy", "environment"])
def test_preflight_checks_real_logic_with_mocked_os(monkeypatch, drift):
    plan = dict(envelope(), method="group_sparse_lasso")
    for name, value in harness.capacity.THREAD_ENV.items():
        monkeypatch.setenv(name, value)
    if drift == "environment":
        monkeypatch.delenv(next(iter(harness.capacity.THREAD_ENV)))
    original = Path.read_text
    def read(path, *args, **kwargs):
        if str(path) == "/proc/self/cgroup":
            if drift == "cgroup":
                return "0::/user.slice/unbounded\n"
            unit = "other.service" if drift == "unit" else plan["unit"]
            return f"0::/system.slice/{unit}\n"
        if str(path).startswith("/sys/fs/cgroup/"):
            return "max" if drift == "limit" else plan["expected_cgroup"][path.name]
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read)
    props = dict(plan["expected_properties"])
    if drift == "policy":
        props["KillMode"] = "process"
    monkeypatch.setattr(harness.subprocess, "check_output", lambda *a, **kw: "\n".join(f"{k}={v}" for k, v in props.items()))
    def forbidden(*args):
        pytest.fail("group preflight must not load native copula")
    monkeypatch.setattr(harness, "native_preflight", forbidden)
    if drift:
        with pytest.raises(RuntimeError):
            harness.preflight(plan)
    else:
        assert harness.preflight(plan)["native"] is None


@pytest.mark.parametrize("key,replacement", [
    ("labels", np.full(24, np.nan)), ("labels", np.zeros(24, dtype=int)),
    ("mapping", np.array([0, 0, 1, 2, 3])), ("mapping", np.arange(5, dtype=float)),
    ("mapping", np.array([0, 1, 2, 3, 12])), ("prepared", np.zeros((24, 5), dtype=np.float32)),
])
def test_resealed_invalid_arrays(captured, key, replacement):
    path, data, _ = captured
    spec = data["artifacts"][key]
    artifact = path.parent / spec["file"]
    np.save(artifact, replacement)
    spec.update(sha256=harness.capacity.sha(artifact), shape=list(replacement.shape),
                dtype=str(replacement.dtype), bytes_sha256=hashlib.sha256(replacement.tobytes()).hexdigest())
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="schema"):
        load(path)


@pytest.mark.parametrize("section,key,value", [
    (None, "unit", "unbounded.service"), ("expected_cgroup", "cpu.max", "max 100000"),
    ("expected_cgroup", "memory.max", "0"), ("expected_cgroup", "memory.swap.max", "max"),
    ("expected_properties", "KillMode", "process"), ("expected_properties", "RuntimeMaxUSec", "infinity"),
])
def test_prepare_rejects_unbounded_envelopes(captured, tmp_path, monkeypatch, section, key, value):
    path, _, _ = captured
    config = envelope()
    (config if section is None else config[section])[key] = value
    env = tmp_path / "bad-envelope.json"
    env.write_text(json.dumps(config))
    output = tmp_path / "bad-plan.json"
    with pytest.raises(ValueError):
        harness.prepare(path, harness.capacity.sha(path), "group_sparse_lasso", output, env)
    assert not output.exists()
