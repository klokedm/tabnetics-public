"""Fold-local CPU controls for the shared augmentation slot (opt-in research).

Run ``python -m tabnetics.feature_selection.classical_controls --help``.
This scaffold does not reproduce a cached production B0: its explicit baseline
is training-fold ANOVA top-k, recorded in every output. No outcome promotes it.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import io
import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .augmentation_slot import (
    AugmentationSlotConfig, build_support_only_null_design,
    finalize_closeout_decision, jmi_admit, native_null_proposals,
)
from .methods.filter import anova_f_selection, mrmr_jmi_selection
from .stability_base import ClusterStability, _normalize_vector_01

CLASSICAL_RANKERS = ("anova_f", "cluster_stability", "mrmr_jmi")


@dataclass(frozen=True)
class ClassicalControlConfig:
    core_size: int = 10
    budgets: tuple[int, ...] = (0, 5, 10, 25)
    random_draws: int = 20
    views: int = 3
    cv_splits: int = 3
    cv_repeats: int = 3
    seed: int = 307
    bootstrap_iterations: int = 10
    rank_pool_cap: int = 320
    rankers: tuple[str, ...] = CLASSICAL_RANKERS
    slot: AugmentationSlotConfig = field(default_factory=AugmentationSlotConfig)

    def validate(self) -> None:
        if self.core_size < 1 or self.random_draws < 20 or self.views < 2:
            raise ValueError("positive B0, at least 20 random draws and two views required")
        if self.cv_splits < 2 or self.cv_repeats < 2:
            raise ValueError("repeated CV requires at least two splits and repeats")
        if self.budgets != (0, 5, 10, 25):
            raise ValueError("preregistered budget curve is (0, 5, 10, 25)")
        if not self.rankers or any(name not in CLASSICAL_RANKERS for name in self.rankers):
            raise ValueError("unknown or empty ranker list")
        if self.rank_pool_cap < 1 or self.bootstrap_iterations < 2:
            raise ValueError("positive rank pool and at least two bootstraps required")
        if self.slot.proposal_pool_multiplier != 4:
            raise ValueError("same-slot control requires a 4x proposal pool")
        self.slot.validate()


def _rank01(scores: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0, posinf=np.finfo(float).max)
    return (rankdata(values, method="average") - 1.0) / max(1, values.size - 1)


def classical_rank(name: str, X: np.ndarray, y: np.ndarray, *, seed: int,
                   config: ClassicalControlConfig) -> np.ndarray:
    """Use actual repository rankers; no mixed MI/F proxy for named methods."""
    width = X.shape[1]
    if name == "anova_f":
        result, _ = anova_f_selection(X, y, width, f_classif)
        return _rank01(result["all_scores"])

    def prefilter(features, labels, *, max_features):
        result, _ = anova_f_selection(features, labels, features.shape[1], f_classif)
        scores = np.nan_to_num(result["all_scores"], nan=0.0, posinf=np.finfo(float).max)
        return np.argsort(-scores, kind="stable")[:min(max_features, config.rank_pool_cap)]

    if name == "mrmr_jmi":
        result, scores = mrmr_jmi_selection(
            X, y, min(width, config.rank_pool_cap), random_state=seed,
            mi_scorer=mutual_info_classif, prefilter_fn=prefilter,
            normalize_fn=_normalize_vector_01, mrmr_max_features=config.rank_pool_cap,
            mrmr_redundancy_weight=0.5,
        )
        if not result or not result.get("complete"):
            raise ValueError("repository mrmr_jmi ranker did not complete")
        # Forward selection order is the rank; unvisited capped features tie last.
        values = np.zeros(width, dtype=float)
        selected = np.asarray(result["selected_indices"], dtype=int)
        values[selected] = np.arange(selected.size, 0, -1)
        return _rank01(values)
    if name == "cluster_stability":
        runner = ClusterStability(
            subsample_fraction=0.75, selection_threshold=0.5,
            n_bootstrap_iterations=config.bootstrap_iterations, random_state=seed,
            problem_type="classification", linear_svm_max_iter=5000,
            mrmr_max_features=config.rank_pool_cap, parallel_n_jobs=1,
        )
        result, scores = runner.run(X, y, min(width, config.rank_pool_cap), prefilter)
        if not result:
            raise ValueError("repository cluster_stability ranker produced no result")
        return _rank01(np.asarray([scores[index] for index in range(width)]))
    raise ValueError(f"unknown ranker {name}")


def build_rank_evidence(X: np.ndarray, y: np.ndarray, *, name: str, seed: int,
                        config: ClassicalControlConfig) -> dict[str, np.ndarray]:
    """Construct train-only paired real/shadow/null ranks on stratified views."""
    splitter = StratifiedShuffleSplit(n_splits=config.views, train_size=0.8, random_state=seed)
    real, shadow, label_null = [], [], []
    for view, (rows, _) in enumerate(splitter.split(X, y)):
        view_seed = (seed + 1009 * (view + 1)) % (2**32)
        support, labels = X[rows], y[rows]
        null = build_support_only_null_design(support, labels, seed=view_seed)
        paired = np.column_stack([support, null.shadow_support])
        if name == "random_pool":
            rng = np.random.default_rng(view_seed)
            ranks = _rank01(rng.random(paired.shape[1]))
            null_ranks = _rank01(rng.random(paired.shape[1]))
        else:
            ranks = classical_rank(name, paired, labels, seed=view_seed, config=config)
            null_ranks = classical_rank(name, paired, null.label_null, seed=view_seed, config=config)
        real.append(ranks[:X.shape[1]])
        shadow.append(ranks[X.shape[1]:])
        label_null.append(null_ranks[:X.shape[1]])
    matrix = np.asarray(real)
    return dict(real_rank=matrix.mean(axis=0), shadow_rank=np.mean(shadow, axis=0),
                label_null_rank=np.mean(label_null, axis=0), rank_std=matrix.std(axis=0),
                ranks_by_view=matrix)


def portfolio_core_builder(selector_factory: Callable, *, core_size: int) -> Callable:
    """Fit a fresh configured repository portfolio using training arrays only.

    The factory receives only the fold seed and must return a new unfitted
    FeatureSelector-compatible instance. No fitted global core is reused.
    """
    def build(X_train, y_train, *, seed):
        selector = selector_factory(seed=seed)
        _, result = selector.fit_transform(
            X_train, y_train, n_final_features=min(core_size, X_train.shape[1]),
            return_result_object=True,
        )
        indices = np.asarray(result.selected_feature_indices, dtype=int).reshape(-1)
        if not indices.size or len(set(indices.tolist())) != indices.size:
            raise ValueError("portfolio B0 must contain unique nonempty feature indices")
        if (indices < 0).any() or (indices >= X_train.shape[1]).any():
            raise ValueError("portfolio B0 indices are outside training feature space")
        return tuple(indices.tolist())
    return build


def training_fold_selections(X_train: np.ndarray, y_train: np.ndarray, *,
                             config: ClassicalControlConfig, seed: int,
                             core_builder: Callable | None = None) -> list[dict]:
    """Selection seam accepts training arrays only, never validation labels.

    A production B0 adapter may be supplied, but must fit using these arrays.
    The command-line scaffold uses the explicit ANOVA baseline.
    """
    config.validate()
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train)
    if X.ndim != 2 or X.shape[0] != y.size or not np.isfinite(X).all():
        raise ValueError("selection requires finite aligned training X/y")
    if core_builder is None:
        core_ranks = classical_rank("anova_f", X, y, seed=seed, config=config)
        core = tuple(np.argsort(-core_ranks, kind="stable")[:min(config.core_size, X.shape[1])].tolist())
    else:
        core = tuple(int(i) for i in core_builder(X, y, seed=seed))
    records = []
    for source, draw in [(name, -1) for name in config.rankers] + [("random_pool", i) for i in range(config.random_draws)]:
        arm_seed = (seed + 104729 * (draw + 1)) % (2**32)
        evidence = build_rank_evidence(X, y, name=source, seed=arm_seed, config=config)
        for budget in config.budgets:
            proposals, diagnostics = native_null_proposals(
                **evidence, protected_core=core, config=config.slot, addition_budget=budget,
            )
            additions, ledger = jmi_admit(
                X, y, protected_core=core, proposals=proposals,
                real_rank=evidence["real_rank"], budget=budget,
                discretization_bins=config.slot.discretization_bins,
            )
            decision = finalize_closeout_decision(
                "protected_native_null_jmi", protected_core=core, additions=additions,
                n_features=X.shape[1], reason="classical_same_slot_control",
                diagnostics=diagnostics, addition_budget=budget,
            )
            records.append(dict(source=source, draw=draw, seed=arm_seed, budget=budget,
                                decision=asdict(decision), jmi_ledger=list(ledger)))
    return records


def evaluate_fold(X: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, *,
                  config: ClassicalControlConfig, seed: int, core_builder=None) -> list[dict]:
    """Fit all preprocessing, B0, rankers, gates, and estimators inside the fold."""
    train, test = np.asarray(train, dtype=int), np.asarray(test, dtype=int)
    if np.intersect1d(train, test).size or not train.size or not test.size:
        raise ValueError("fold rows must be nonempty and disjoint")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    training = scaler.fit_transform(imputer.fit_transform(X[train]))
    validation = scaler.transform(imputer.transform(X[test]))
    selections = training_fold_selections(training, y[train], config=config, seed=seed, core_builder=core_builder)
    cache = {}
    output = []
    for selection in selections:
        columns = tuple(selection["decision"]["final"])
        if columns not in cache:
            models = {
                "lr": LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=seed),
                "rbf_svc": SVC(C=1.0, gamma="scale", kernel="rbf"),
                "rf": RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=1),
            }
            cache[columns] = {}
            for name, model in models.items():
                model.fit(training[:, columns], y[train])
                cache[columns][name] = float(balanced_accuracy_score(y[test], model.predict(validation[:, columns])))
        for name, score in cache[columns].items():
            output.append({**selection, "downstream": name, "balanced_accuracy": score})
    return output


def run_repeated_cv(X: np.ndarray, y: np.ndarray, *, config: ClassicalControlConfig,
                    core_builder=None, core_source: str = "anova_scaffold",
                    portfolio_config: dict | None = None, folds=None) -> dict:
    config.validate()
    if core_source not in {"anova_scaffold", "portfolio"}:
        raise ValueError("unknown B0 source")
    if (core_source == "portfolio") != (core_builder is not None):
        raise ValueError("portfolio B0 requires an explicit training-fold selector factory")
    X, y = np.asarray(X, dtype=float), np.asarray(y).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[1] < 1:
        raise ValueError("X/y dimensions are invalid")
    if np.isinf(X).any() or np.unique(y).size < 2:
        raise ValueError("infinite inputs or fewer than two classes")
    splitter = RepeatedStratifiedKFold(n_splits=config.cv_splits, n_repeats=config.cv_repeats, random_state=config.seed)
    records = []
    for fold, (train, test) in enumerate(splitter.split(X, y)):
        if folds is not None and fold not in folds:
            continue
        for record in evaluate_fold(X, y, train, test, config=config, seed=config.seed + fold, core_builder=core_builder):
            records.append({"fold": fold, "train_rows": train.tolist(), "test_rows": test.tolist(), **record})
    return {"schema": "classical_augmentation_controls_v1", "config": asdict(config),
            "baseline": core_source, "portfolio_config": portfolio_config,
            "mrmr_semantics": "repository mrmr_jmi legacy MI relevance minus Pearson redundancy; shared slot admission uses three-term JMI",
            "status": "research_only_no_promotion", "records": records}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="trusted numeric NPZ with X and y (allow_pickle=False)")
    source.add_argument("--parquet", type=Path, help="snapshot parquet with 'features' and 'label' columns")
    parser.add_argument("--rankers", nargs="+", choices=CLASSICAL_RANKERS, default=list(CLASSICAL_RANKERS))
    parser.add_argument("--folds", nargs="+", type=int, help="subset of repeated-CV fold indices (parallel runs)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core-source", required=True, choices=("anova_scaffold", "portfolio"))
    parser.add_argument("--portfolio-config", type=Path, help="JSON FeatureSelector constructor kwargs for the pinned all-method portfolio")
    parser.add_argument("--core-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=307)
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--cv-repeats", type=int, default=3)
    args = parser.parse_args(argv)
    builder, portfolio_config = None, None
    if args.core_source == "portfolio":
        if args.portfolio_config is None:
            parser.error("--core-source portfolio requires --portfolio-config")
        from .base import FeatureSelector
        portfolio_config = json.loads(args.portfolio_config.read_text())
        if not isinstance(portfolio_config, dict):
            parser.error("portfolio config must be a JSON object")
        if portfolio_config.get("selection_strategy", "mnpo_portfolio") != "mnpo_portfolio":
            parser.error("portfolio B0 requires selection_strategy=mnpo_portfolio")
        if portfolio_config.get("enabled_methods") is not None:
            parser.error("portfolio controls require enabled_methods=null (all default-enabled methods)")
        options = {**portfolio_config, "selection_strategy": "mnpo_portfolio",
                   "enabled_methods": None, "parallel_n_jobs": 1}
        def factory(*, seed):
            return FeatureSelector(**{**options, "random_state": seed})
        builder = portfolio_core_builder(factory, core_size=args.core_size)
        portfolio_config = options
    elif args.portfolio_config is not None:
        parser.error("--portfolio-config is only valid for portfolio B0")
    config = ClassicalControlConfig(core_size=args.core_size, seed=args.seed, cv_splits=args.cv_splits,
                                    cv_repeats=args.cv_repeats, rankers=tuple(args.rankers))
    folds = set(args.folds) if args.folds else None
    if args.parquet is not None:
        import pandas as pd
        input_bytes = args.parquet.read_bytes()
        table = pd.read_parquet(io.BytesIO(input_bytes))
        X, y = np.asarray(table["features"].tolist(), dtype=float), np.asarray(table["label"].tolist())
        result = run_repeated_cv(X, y, config=config, core_builder=builder, core_source=args.core_source,
                                 portfolio_config=portfolio_config, folds=folds)
    else:
        input_bytes = args.input.read_bytes()
        with np.load(io.BytesIO(input_bytes), allow_pickle=False) as data:
            result = run_repeated_cv(data["X"], data["y"], config=config, core_builder=builder,
                                     core_source=args.core_source, portfolio_config=portfolio_config, folds=folds)
    result["input_sha256"] = hashlib.sha256(input_bytes).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
