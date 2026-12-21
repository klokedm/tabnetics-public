"""Opt-in multi-omics classification with explicit assay blocks and feature budgets."""

import numbers

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from tabnetics.multiomics.ipf import BlockPenaltyLogisticClassifier
from tabnetics.pipeline.preprocessing import WithinSampleAssayTransformer
from tabnetics.pipeline.resampling import FitResamplingContext, resolve_cv


class MultiOmicsClassifier(ClassifierMixin, BaseEstimator):
    """Fit supervised per-assay selection followed by IPF or OOF-weighted late fusion.

    Blocks map names to disjoint raw numeric column indices. Budgets are positive
    per-block feature counts. Optional transforms and annotation groups use the
    coordinates within each block. Late fusion fits each expert only where its
    assay was observed. Rows without an available expert receive the training
    class prior. IPF is a separate binary early-fusion comparator.
    """

    def __init__(self, blocks, budgets, *, fusion="late", transforms=None, annotation_groups=None,
                 penalty_factors=None, cv=5, random_state=42):
        self.blocks = blocks
        self.budgets = budgets
        self.fusion = fusion
        self.transforms = transforms
        self.annotation_groups = annotation_groups
        self.penalty_factors = penalty_factors
        self.cv = cv
        self.random_state = random_state

    def _layout(self, width):
        if not self.blocks or set(self.budgets) != set(self.blocks):
            raise ValueError("Provide a feature budget for each named assay block")
        if self.fusion not in {"late", "ipf"}:
            raise ValueError("Choose 'late' or 'ipf' for multi-omics fusion")
        for mapping in (self.transforms, self.annotation_groups, self.penalty_factors):
            if mapping is not None and set(mapping) - set(self.blocks):
                raise ValueError("Multi-omics options reference an unknown assay block")
        if self.fusion == "late" and self.penalty_factors is not None:
            raise ValueError("Block penalty factors apply only to IPF")
        layout = {}
        seen = set()
        for name, columns in self.blocks.items():
            cols = np.asarray(columns)
            if (cols.ndim != 1 or not cols.size or cols.dtype.kind not in "iu"
                    or np.any(cols < 0) or np.any(cols >= width)):
                raise ValueError(f"Invalid source columns for assay {name!r}")
            if len(set(cols)) != len(cols) or seen.intersection(cols):
                raise ValueError("Assay blocks require distinct, nonoverlapping columns")
            k = self.budgets[name]
            if isinstance(k, bool) or not isinstance(k, numbers.Integral) or k < 1:
                raise ValueError(f"Invalid feature budget for assay {name!r}")
            seen.update(cols)
            layout[name] = cols.copy()
        return layout

    def _fit_views(self, X, y):
        views = {}
        for name, cols in self.layout_.items():
            matrix = X[:, cols]
            observed = np.isfinite(matrix).any(axis=1)
            if np.unique(y[observed]).size != len(self.classes_):
                continue
            steps = []
            mode = (self.transforms or {}).get(name)
            if mode:
                groups = (self.annotation_groups or {}).get(name)
                steps.append(("assay", WithinSampleAssayTransformer(mode, groups)))
            steps.extend([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("select", SelectKBest(f_classif, k=min(self.budgets[name], len(cols)))),
            ])
            if self.fusion == "late":
                steps.extend([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))])
            views[name] = Pipeline(steps).fit(matrix[observed], y[observed])
        return views

    def _view_probabilities(self, X, views):
        # Missing predictions remain zero until weights are renormalized per row.
        scores = np.zeros((len(X), len(self.layout_), len(self.classes_)))
        present = np.zeros(scores.shape[:2], dtype=bool)
        for i, (name, cols) in enumerate(self.layout_.items()):
            matrix = X[:, cols]
            available = np.isfinite(matrix).any(axis=1)
            if name in views and np.any(available):
                scores[available, i, :] = views[name].predict_proba(matrix[available])
                present[available, i] = True
        return scores, present

    def _learn_weights(self, X, y, context):
        _, encoded, counts = np.unique(y, return_inverse=True, return_counts=True)
        if isinstance(self.cv, bool) or not isinstance(self.cv, numbers.Integral) or self.cv < 2:
            raise ValueError("cv must be an integer of at least two")
        n_splits = min(self.cv, int(counts.min()))
        if n_splits < 2:
            raise ValueError("Late-fusion OOF weighting requires at least two examples per class")
        plan = resolve_cv(context, y, n_splits=n_splits, seed=self.random_state,
                          purpose="multiomics_fusion_oof", stratified=True)
        correct, availability, fold_counts = [], [], []
        for train, valid in plan.index_pairs():
            train, valid = np.asarray(train), np.asarray(valid)
            views = self._fit_views(X[train], y[train])
            probabilities, present = self._view_probabilities(X[valid], views)
            eligible = present.any(axis=1)
            correct.append(probabilities[np.arange(len(valid)), :, encoded[valid]][eligible])
            availability.append(present[eligible])
            fold_counts.append({"train": len(train), "validation": len(valid),
                                "scored": int(eligible.sum()), "experts": list(views)})
        truth, present = np.concatenate(correct), np.concatenate(availability)
        if not len(truth):
            raise ValueError("No inner validation rows have an eligible assay expert")

        # A training assay confined to one site can yield no eligible OOF predictions.
        supported = present.any(axis=0)
        truth, present = truth[:, supported], present[:, supported]
        weights = np.zeros(len(self.layout_))
        if supported.sum() == 1:
            weights[supported] = 1.
            return weights, fold_counts, plan.fingerprint

        def loss(weights):
            prob = (truth @ weights) / (present @ weights)
            return -np.mean(np.log(np.maximum(prob, np.finfo(float).tiny)))

        n = int(supported.sum())
        result = minimize(loss, np.full(n, 1 / n), method="SLSQP",
                          bounds=[(1e-8, 1.)] * n,
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.}])
        if not result.success:
            raise ValueError(f"Could not fit OOF fusion weights: {result.message}")
        weights[supported] = result.x
        return weights, fold_counts, plan.fingerprint

    def fit(self, X, y, *, resampling_context=None):
        for name in ("views_", "model_", "weights_", "fold_counts_", "oof_plan_fingerprint_",
                     "selected_indices_", "fusion_"):
            self.__dict__.pop(name, None)
        X, y = check_X_y(X, y, dtype=float, ensure_all_finite="allow-nan")
        check_classification_targets(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        if len(counts) < 2:
            raise ValueError("Multi-omics classification requires at least two classes")
        self.layout_ = self._layout(X.shape[1])
        self.n_features_in_ = X.shape[1]
        self.prior_ = counts / len(y)
        views = self._fit_views(X, y)
        if self.fusion == "late":
            context = resampling_context if resampling_context is not None else FitResamplingContext.iid(len(y))
            self.weights_, self.fold_counts_, self.oof_plan_fingerprint_ = self._learn_weights(X, y, context)
        else:
            if len(views) != len(self.layout_):
                raise ValueError("IPF requires all classes to be represented in each training assay")
            parts = [view.transform(X[:, self.layout_[name]]) for name, view in views.items()]
            ends = np.cumsum([0] + [part.shape[1] for part in parts])
            blocks = [np.arange(start, end) for start, end in zip(ends[:-1], ends[1:])]
            penalties = [(self.penalty_factors or {}).get(name, 1.) for name in views]
            self.model_ = BlockPenaltyLogisticClassifier(blocks, penalties, random_state=self.random_state)
            self.model_.fit(np.column_stack(parts), y)
        self.selected_indices_ = {
            name: self.layout_[name][view.named_steps["select"].get_support()].tolist()
            for name, view in views.items()
        }
        self.fusion_ = self.fusion
        self.views_ = views
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "views_")
        X = check_array(X, dtype=float, ensure_all_finite="allow-nan")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Multi-omics prediction requires the fitted assay columns")
        if self.fusion_ == "ipf":
            parts = [view.transform(X[:, self.layout_[name]]) for name, view in self.views_.items()]
            return self.model_.predict_proba(np.column_stack(parts))
        scores, present = self._view_probabilities(X, self.views_)
        weights = present * self.weights_
        total = weights.sum(axis=1)
        result = np.tile(self.prior_, (len(X), 1))
        observed = total > 0
        result[observed] = np.einsum("nbc,nb->nc", scores[observed], weights[observed]) / total[observed, None]
        return result

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]
