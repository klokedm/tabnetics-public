"""Exact legacy group discovery/proximal oracles (T-307-GROUP-MEM)."""
import warnings

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from tabnetics.feature_selection.methods import group_fs as module


def test_sanitization_uses_only_rows_and_preserves_input(monkeypatch):
    X = np.random.default_rng(323).normal(size=(20, 23))
    X[:, 0] = np.nan
    before = X.copy()
    original = np.nan_to_num
    shapes = []

    def bounded(values, *args, **kwargs):
        shapes.append(np.shape(values))
        assert np.ndim(values) == 1 and len(values) < X.shape[1]
        return original(values, *args, **kwargs)

    monkeypatch.setattr(module.np, "nan_to_num", bounded)
    with np.errstate(invalid="ignore", divide="ignore"):
        module.discover_feature_groups(X)
    assert shapes == [(width,) for width in range(22, -1, -1)]
    np.testing.assert_array_equal(X, before)


def legacy_distances(X):
    corr = np.corrcoef(np.asarray(X, dtype=float), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, 2.0)
    return np.asarray([float(dist[i,j]) for i in range(dist.shape[0])
                       for j in range(i+1,dist.shape[1])], dtype=float)


def legacy_groups(X, distance_threshold=.7, max_group_size=50):
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[1] <= 1:
        return np.zeros(max(1, arr.shape[1] if arr.ndim == 2 else 0),dtype=int)
    condensed = legacy_distances(arr)
    if condensed.size == 0:
        return np.zeros(arr.shape[1], dtype=int)
    groups = np.asarray(fcluster(linkage(condensed,method="average"),
                        t=float(np.clip(distance_threshold,.01,1.99)),criterion="distance"),dtype=int)-1
    maximum = int(max(2,max_group_size))
    next_group = int(groups.max())+1
    for group in range(int(groups.max())+1):
        members = np.where(groups==group)[0]
        if members.size > maximum:
            for split in range(1,int(np.ceil(members.size/maximum))):
                groups[members[split*maximum:(split+1)*maximum]] = next_group
                next_group += 1
    return groups


def legacy_prox(coef, groups, lam_group, **unused):
    out = coef.copy()
    for group in range(int(groups.max())+1):
        idx = np.where(groups==group)[0]
        if idx.size == 0:
            continue
        block = out[idx]
        norm = float(np.linalg.norm(block))
        scale = max(0.0,1.0-lam_group*np.sqrt(float(idx.size))/max(norm,1e-12))
        out[idx] = block*scale
    return out


@pytest.mark.parametrize("kind", ["random","ties","constant","nonfinite"])
@pytest.mark.parametrize("threshold", [-1,.01,.7,1,2,np.nan])
@pytest.mark.parametrize("max_group_size", [2,5,50])
def test_exact_groups_and_condensed(kind,threshold,max_group_size,monkeypatch):
    rng = np.random.default_rng(318)
    X = rng.normal(size=(31,17))
    if kind == "ties":
        X[:,1:8] = X[:,[0]]
        X[:,8:12] = -X[:,[0]]
    elif kind == "constant":
        X[:,::3] = 7
    elif kind == "nonfinite":
        X[0,0] = np.nan
        X[1,1] = np.inf
        X[2,2] = -np.inf
    captured = []
    def capture(distances, **kwargs):
        captured.append(distances.copy())
        return linkage(distances,**kwargs)
    monkeypatch.setattr(module,"linkage",capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        expected_dist = legacy_distances(X)
        expected = legacy_groups(X,threshold,max_group_size)
        actual = module.discover_feature_groups(X,distance_threshold=threshold,max_group_size=max_group_size)
    np.testing.assert_array_equal(captured[0],expected_dist)
    np.testing.assert_array_equal(actual,expected)


def test_linkage_cut_nextafter_boundaries():
    X = np.random.default_rng(11).normal(size=(23,9))
    heights = linkage(legacy_distances(X),method="average")[:,2]
    for height in heights:
        for threshold in (height,np.nextafter(height,-np.inf),np.nextafter(height,np.inf)):
            np.testing.assert_array_equal(module.discover_feature_groups(X,distance_threshold=threshold,max_group_size=2),
                                          legacy_groups(X,threshold,2))


@pytest.mark.parametrize("groups", [np.array([2,0,2,7,0,-1]),np.zeros(6,dtype=int),np.arange(6),np.full(6,-1)])
@pytest.mark.parametrize("lam", [0,.02,1,100])
def test_prox_and_solver_exact(groups,lam,monkeypatch):
    coef = np.array([0.,1.,-2.,4.,-5.,1e-15])
    np.testing.assert_array_equal(module._prox_group_l21(coef,groups,lam),legacy_prox(coef,groups,lam))
    X = np.random.default_rng(18).normal(size=(27,6))
    y = np.where(np.arange(27)%2,1.,-1.)
    actual = module._sparse_group_lasso_coef(X,y,groups,alpha=lam,max_iter=40,tol=0)
    monkeypatch.setattr(module,"_prox_group_l21",legacy_prox)
    expected = module._sparse_group_lasso_coef(X,y,groups,alpha=lam,max_iter=40,tol=0)
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize("shape", [(0,0),(1,1),(7,0),(7,1)])
def test_degenerate_group_shapes(shape):
    X = np.ones(shape)
    np.testing.assert_array_equal(module.discover_feature_groups(X),legacy_groups(X))
