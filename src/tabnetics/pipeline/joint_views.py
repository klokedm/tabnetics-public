"""Opt-in joint classifier and feature search on dense numeric inputs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from numbers import Integral

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from tabnetics.classification.backends import SklearnBackend
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.classification.conformance import (
    ProbabilityRequirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)
from tabnetics.classification.registry import DEFAULT_CLASSIFIER_REGISTRY
from tabnetics.classification.view_selection import (
    VIEW_RULES,
    check_threshold,
    choose_views,
)
from tabnetics.core.rank_geometry import classification_labels
from tabnetics.feature_selection import PairCoverageSelector

from .joint_bundle import (
    GAUSSIAN,
    LINEAR,
    JointViewPredictor,
    ViewParameters,
    numeric_input,
)
from .resampling import (
    FitResamplingContext,
    ResamplingPolicy,
    ScoringSplitPlan,
    ensure_fit_resampling_context,
    materialize_scoring_plan,
    resolve_cv,
    typed_scalar_key,
    validate_scoring_plan,
)

JOINT_VIEW_PURPOSE = "joint_view_cv"


def _integer(value, lower, upper, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not lower <= value <= upper
    ):
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")


def _requests(config, width):
    _integer(config.cv, 2, 20, "cv")
    _integer(config.random_state, 0, 2**32 - 1, "random_state")
    check_threshold(config.min_gain, "min_gain")
    check_threshold(config.min_disagreement, "min_disagreement")
    if type(config.stable_gaussian) is not bool:
        raise ValueError("stable_gaussian must be boolean")
    custom = isinstance(config.selection_rule, ComparisonRule)
    if type(config.blend) is not bool or (
        not custom and config.selection_rule not in VIEW_RULES
    ):
        raise ValueError(f"Expected boolean blend and selection_rule in {VIEW_RULES}")
    if custom and config.blend:
        raise ValueError("A constrained single choice requires blend=False")
    for option in ("classifiers", "budgets", "rankers"):
        values = getattr(config, option)
        if not isinstance(values, (list, tuple)) or len(values) != len(set(values)):
            raise ValueError(f"{option} must be a sequence of distinct values")
    if not config.classifiers:
        raise ValueError("Provide at least one classifier")
    names = tuple(
        DEFAULT_CLASSIFIER_REGISTRY.canonical_name(n) for n in config.classifiers
    )
    if len(set(names)) != len(names):
        raise ValueError("Duplicate classifier aliases")
    if any(r not in ("anova", "pair_coverage") for r in config.rankers):
        raise ValueError("Unknown feature ranker")
    if config.budgets and not config.rankers:
        raise ValueError("Feature budgets require at least one ranker")
    views = {"full": width}
    for size in config.budgets:
        _integer(size, 1, 1_000_000, "budget")
        if size < width:
            for ranker in config.rankers:
                views[f"{ranker}:{size}"] = int(size)
    if len(names) * len(views) > 32:
        raise ValueError("Joint search is bounded to 32 classifier/view pairs")
    candidates = {}
    rejected = {}
    for view, size in views.items():
        for name in names:
            key = f"{name}/{view}"
            if name not in LINEAR + GAUSSIAN:
                rejected[key] = "unsupported_genuine_probability_refit"
            elif name == "dlda" and size > 512:
                rejected[key] = "dense_covariance_width_over_512"
            else:
                candidates[key] = (name, view)
    if not candidates:
        raise ValueError(f"No supported genuine probability refit: {rejected}")
    return candidates, rejected


def _index(values):
    index = getattr(values, "index", None)
    return None if index is None or callable(index) else tuple(index)


def _keys(values):
    return tuple(map(typed_scalar_key, values))


def _plan(X, y, labels, groups, context, plan, cv, seed):
    index = _index(X)
    for vector in (y, groups):
        ids = _index(vector)
        if index is None:
            index = ids
        if ids is not None and index is not None and _keys(ids) != _keys(index):
            raise ValueError("Mismatched labeled row order")
    if groups is not None and (
        np.ma.isMaskedArray(groups)
        or np.ndim(groups) != 1
        or len(groups) != len(labels)
    ):
        raise ValueError("Expected one unmasked group ID per row")
    if context is not None and groups is not None:
        raise ValueError("Supply groups or resampling_context, not both")
    if context is None:
        grouped = groups is not None
        context = FitResamplingContext(
            len(labels),
            row_ids=index if index is not None else (),
            groups=tuple(groups) if grouped else (),
            policy=ResamplingPolicy(
                kind="stratified_group", enforced_boundaries=("groups",)
            )
            if grouped
            else ResamplingPolicy(kind="stratified"),
        )
    context = ensure_fit_resampling_context(context, n_rows=len(labels))
    if index is not None and _keys(context.row_ids) != _keys(index):
        raise ValueError("Context row IDs must match the labeled input order")
    if context.sample_weights:
        raise ValueError("Joint view selection does not support sample weights")
    if context.policy.temporal_order_required:
        raise ValueError("Forward temporal plans cannot provide full OOF coverage")
    for field in ("groups", "patient_ids", "site_ids", "batch_ids"):
        if getattr(context, field) and field not in context.policy.enforced_boundaries:
            raise ValueError(f"Unprotected context boundary: {field}")
    if plan is None:
        resolved = resolve_cv(
            context,
            labels,
            n_splits=cv,
            seed=seed,
            purpose=JOINT_VIEW_PURPOSE,
            stratified=True,
        )
        plan = materialize_scoring_plan(
            context,
            y=labels,
            purpose=JOINT_VIEW_PURPOSE,
            index_pairs=resolved.index_pairs(),
            expected_n_splits=cv,
        )
    else:
        plan = validate_scoring_plan(
            plan, context=context, y=labels, purpose=JOINT_VIEW_PURPOSE
        )
        if plan.expected_n_splits != cv:
            raise ValueError("Scoring plan does not match cv")
        if context.supplied_splits:
            resolved = resolve_cv(
                context, labels, n_splits=cv, seed=seed, purpose=JOINT_VIEW_PURPOSE
            )
            if plan.index_pairs() != resolved.index_pairs():
                raise ValueError("Plan contradicts supplied context splits")
    pairs = [(np.asarray(a), np.asarray(b)) for a, b in plan.index_pairs()]
    if not np.array_equal(
        np.sort(np.concatenate([b for _, b in pairs])), np.arange(len(labels))
    ):
        raise ValueError("Expected one out-of-fold prediction per row")
    classes = np.unique(labels)
    if any(not np.array_equal(np.unique(labels[a]), classes) for a, _ in pairs):
        raise ValueError("Each training fold needs all classes")
    return plan, pairs


def _columns(X, y, view):
    if view == "full":
        return np.arange(X.shape[1])
    ranker, k = view.split(":")
    if ranker == "pair_coverage":
        return PairCoverageSelector(int(k)).fit(X, y).get_support(indices=True)
    # Only fit ANOVA to varying inputs. Put constants last in input order.
    varying = np.flatnonzero(X.max(axis=0) > X.min(axis=0))
    scores = np.full(X.shape[1], -np.inf)
    if len(varying):
        with np.errstate(divide="ignore", invalid="ignore"):
            f, _ = f_classif(X[:, varying], y)
        scores[varying] = np.where(np.isnan(f), -np.inf, f)
    return np.sort(np.argsort(-scores, kind="stable")[: int(k)])


class _StableGaussianNB(GaussianNB):
    """Keep the log normalizer separate from a large common log density."""

    def predict_proba(self, X):
        joint = self.predict_joint_log_proba(X)
        if not np.isfinite(joint).all():
            raise ValueError("Nonfinite Gaussian log densities")
        return softmax(joint, axis=1)


def _fitter(stable_gaussian):
    if stable_gaussian:
        return partial(_fit_candidate, stable_gaussian=True)
    return _fit_candidate


def _fit_candidate(name, X, y, seed, *, stable_gaussian=False):
    # Reuse the registry builder. Logistic candidates normally receive a
    # scaled DFFS representation, so supply that scaling inside this fit.
    models = SklearnBackend(candidate_names=(name,), n_jobs=1)._build_candidates(
        X_train=X, y_train=y, seed=seed, structured_resampling_requested=True
    )
    if name not in models:
        raise ValueError(f"Classifier unavailable: {name}")
    model = models[name]
    if name == "nb" and stable_gaussian:
        step, estimator = model.steps[-1]
        if type(estimator) is not GaussianNB:
            raise ValueError("Expected a GaussianNB final step")
        model.set_params(**{step: _StableGaussianNB(**estimator.get_params())})
    if name in ("lr", "elastic_net_lr"):
        model = make_pipeline(StandardScaler(), model)
    return model.fit(X, y)


def _probabilities(model, name, X, classes):
    descriptor = inspect_fitted_classifier(
        model, canonical_name=name, backend="sklearn"
    )
    response = extract_probability_matrix(
        model,
        X,
        descriptor,
        requirement=ProbabilityRequirement.GENUINE,
        target_classes=classes,
    )
    if not response.available or response.matrix is None:
        raise ValueError(f"Invalid candidate probability output: {response.reason}")
    return response.matrix, descriptor.probability_source


def _cross_fit(X, y, classes, pairs, candidates, rejected, seed, fit_candidate):
    fold_ids = np.empty(len(y), dtype=int)
    oof = {key: np.full((len(y), len(classes)), np.nan) for key in candidates}
    lineage = []
    sources = {key: [] for key in candidates}
    for fold, (train, valid) in enumerate(pairs):
        fold_ids[valid] = fold
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        a = imputer.fit_transform(X[train])
        b = imputer.transform(X[valid])
        fold_columns = {}
        for view in dict.fromkeys(v for _, v in candidates.values()):
            active = [
                (key, name)
                for key, (name, v) in candidates.items()
                if key in oof and v == view
            ]
            if not active:
                continue
            indices = _columns(a, y[train], view)
            fold_columns[view] = indices.tolist() if view != "full" else "all"
            fit, score = (a, b) if view == "full" else (a[:, indices], b[:, indices])
            for key, name in active:
                try:
                    model = fit_candidate(name, fit, y[train], seed)
                    values, source = _probabilities(model, name, score, classes)
                    oof[key][valid] = values
                    sources[key].append(source)
                except (
                    ValueError,
                    TypeError,
                    RuntimeError,
                    ArithmeticError,
                    np.linalg.LinAlgError,
                ) as exc:
                    rejected[key] = f"fold={fold}:{type(exc).__name__}:{exc}"
                    del oof[key]
        lineage.append(fold_columns)
    if not oof:
        raise ValueError(f"No classifier scored all folds: {rejected}")
    return oof, fold_ids, lineage, sources


def _parameters(model, name, view, indices, median):
    if name == "diagonal_shrinkage":
        return ViewParameters(
            name,
            view,
            indices,
            median,
            model.center_,
            model.scale_,
            model.means_,
            np.zeros(len(model.classes_)),
            model.variances_,
        )
    scaler, core = model.steps[0][1], model.steps[-1][1]
    if name == "nb":
        coefficients, intercept, variance = (
            core.theta_,
            np.log(core.class_prior_),
            core.var_,
        )
    else:
        coefficients, intercept, variance = core.coef_, core.intercept_, None
    return ViewParameters(
        name,
        view,
        indices,
        median,
        scaler.mean_,
        scaler.scale_,
        coefficients,
        intercept,
        variance,
    )


def _refit(X, y, classes, weights, candidates, seed, evidence, fit_candidate):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    filled = imputer.fit_transform(X)
    members = []
    for key in weights:
        name, view = candidates[key]
        try:
            indices = _columns(filled, y, view)
            # Training folds take whole rows. Indexing even *all* columns
            # instead yields a Fortran-order copy, changing the scaler's
            # reduction order and sometimes the fitted solver's decisions.
            values = (
                np.ascontiguousarray(filled) if view == "full" else filled[:, indices]
            )
            model = fit_candidate(name, values, y, seed)
            reference, source = _probabilities(model, name, values, classes)
            if not np.array_equal(model.classes_, classes):
                raise ValueError("Unexpected final refit class order")
            params = _parameters(
                model, name, view, indices, imputer.statistics_[indices]
            )
            if not np.allclose(
                reference, params.probabilities(X), rtol=1e-8, atol=1e-10
            ):
                raise ValueError("Numerical replay mismatch")
            evidence["refit_sources"][key] = source
            members.append(params)
        except (
            ValueError,
            TypeError,
            RuntimeError,
            ArithmeticError,
            np.linalg.LinAlgError,
        ) as exc:
            if not members:
                raise ValueError(f"Primary refit {key} failed: {exc}") from exc
            evidence["fallback"] = "companion_refit_failed"
            evidence["rejected"][key] = f"refit:{type(exc).__name__}:{exc}"
            return tuple(members), {members[0].key: 1.0}
    return tuple(members), weights


@dataclass(frozen=True)
class _Training:
    # Fit-local state. The estimator never retains the matrix or OOF rows.
    X: np.ndarray
    columns: tuple[str, ...] | None
    labels: np.ndarray
    classes: np.ndarray
    codes: np.ndarray
    plan: ScoringSplitPlan
    oof: dict
    fold_ids: np.ndarray
    lineage: list
    sources: dict
    rejected: dict
    stable_gaussian: bool


def _prepare(config, X, y, groups, resampling_context, plan):
    values, names = numeric_input(X)
    labels = classification_labels(y)
    classes, codes = np.unique(labels, return_inverse=True)
    if len(classes) < 2 or labels.shape != (len(values),):
        raise ValueError("Expected one label per row and at least two classes")
    candidates, rejected = _requests(config, values.shape[1])
    plan, pairs = _plan(
        X, y, labels, groups, resampling_context, plan, config.cv, config.random_state
    )
    oof, fold_ids, lineage, sources = _cross_fit(
        values,
        labels,
        classes,
        pairs,
        candidates,
        rejected,
        config.random_state,
        _fitter(config.stable_gaussian),
    )
    return _Training(
        values,
        names,
        labels,
        classes,
        codes,
        plan,
        oof,
        fold_ids,
        lineage,
        sources,
        rejected,
        config.stable_gaussian,
    )


class JointViewClassifier(ClassifierMixin, BaseEstimator):
    """Compare numeric views and genuine-probability classifiers on the same folds.

    Always include the full matrix. For each smaller budget, rank on that
    training partition using each requested ranker. An empty budgets tuple
    requests just the full view. The paired_prefer_full rule retains the
    paired winner's classifier on all columns when it is competitive.
    The optional blend admits at most one complementary challenger.
    Set stable_gaussian=True to normalize Gaussian joint log densities with
    a shifted softmax during cross-fitting and refitting. This may change
    candidate eligibility when a validation feature is constant in training.
    See the joint view guide for assumptions.
    """

    def __init__(
        self,
        *,
        classifiers=("lr", "diagonal_shrinkage", "nb"),
        budgets=(16, 64),
        rankers=("anova", "pair_coverage"),
        cv=5,
        selection_rule="mean",
        blend=False,
        min_gain=0.002,
        min_disagreement=0.02,
        random_state=0,
        stable_gaussian=False,
    ):
        self.classifiers = classifiers
        self.budgets = budgets
        self.rankers = rankers
        self.cv = cv
        self.selection_rule = selection_rule
        self.blend = blend
        self.min_gain = min_gain
        self.min_disagreement = min_disagreement
        self.random_state = random_state
        self.stable_gaussian = stable_gaussian

    def __sklearn_is_fitted__(self):
        return hasattr(self, "predictor_")

    def fit(
        self,
        X,
        y,
        *,
        groups=None,
        resampling_context=None,
        plan=None,
        sample_weight=None,
    ):
        """Learn all decisions on the supplied training rows and refit the chosen members."""
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if sample_weight is not None:
            raise ValueError("Joint view selection does not support sample weights")
        training = _prepare(self, X, y, groups, resampling_context, plan)
        source_ids = groups
        if resampling_context is not None:
            source_ids = (
                resampling_context.site_ids or resampling_context.groups or None
            )
        return self._finish(training, source_ids=source_ids)

    def _finish(self, training, *, source_ids=None):
        values, names = training.X, training.columns
        labels, classes, codes = training.labels, training.classes, training.codes
        plan, fold_ids = training.plan, training.fold_ids
        candidates, rejected = _requests(self, values.shape[1])
        if training.stable_gaussian != self.stable_gaussian:
            raise ValueError("Gaussian normalization must match the shared folds")
        oof = {k: training.oof[k] for k in candidates if k in training.oof}
        if not oof:
            raise ValueError("No complete candidates for the requested profile")
        views = {v for _, v in candidates.values()}
        lineage = [
            {v: c for v, c in fold.items() if v in views} for fold in training.lineage
        ]
        sources = {k: v for k, v in training.sources.items() if k in candidates}
        rejected.update({k: v for k, v in training.rejected.items() if k in candidates})
        costs = {
            key: DEFAULT_CLASSIFIER_REGISTRY.get(candidates[key][0]).relative_cost
            for key in oof
        }
        weights, evidence = choose_views(
            oof,
            codes,
            fold_ids,
            costs=costs,
            rule=self.selection_rule,
            blend=self.blend,
            min_gain=self.min_gain,
            min_disagreement=self.min_disagreement,
            source_ids=source_ids,
            widths={
                key: values.shape[1]
                if candidates[key][1] == "full"
                else int(candidates[key][1].partition(":")[2])
                for key in oof
            }
            if isinstance(self.selection_rule, ComparisonRule)
            else None,
        )
        evidence.update(
            stable_gaussian=self.stable_gaussian,
            plan_fingerprint=plan.fingerprint,
            context_fingerprint=plan.context_fingerprint,
            folds=[split.fingerprint for split in plan.resolved_plan.splits],
            fold_columns=lineage,
            probability_sources=sources,
            rejected=rejected,
            refit_sources={},
        )
        members, weights = _refit(
            values,
            labels,
            classes,
            weights,
            candidates,
            self.random_state,
            evidence,
            _fitter(self.stable_gaussian),
        )
        self.n_features_in_ = values.shape[1]
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        self.classes_ = classes
        self.weights_ = weights
        self.selected_columns_ = {
            member.key: member.columns.copy() for member in members
        }
        self.evidence_ = evidence
        self.predictor_ = JointViewPredictor(
            classes,
            self.n_features_in_,
            names,
            plan.fingerprint,
            members,
            tuple(weights.values()),
        )
        return self

    def predict_proba(self, X):
        """Predict genuine model probabilities in classes_ order."""
        check_is_fitted(self)
        return self.predictor_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self)
        return self.predictor_.predict(X)

    def to_bundle(self):
        """Return JSON-compatible non-executable inference state."""
        check_is_fitted(self)
        return self.predictor_.to_bundle()
