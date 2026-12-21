"""Reproducible factorial comparison of classifier views and blending."""

from __future__ import annotations

import time

from sklearn.base import clone

from tabnetics.pipeline.joint_views import JointViewClassifier, _prepare

PROFILES = {
    "full": (False, False),
    "views": (True, False),
    "blend": (False, True),
    "views_blend": (True, True),
}


def fit_joint_profiles(
    estimator: JointViewClassifier,
    X,
    y,
    *,
    groups=None,
    resampling_context=None,
    plan=None,
):
    """Fit four training-only policies with one common OOF pass.

    Returns the fitted estimators and wall times. The shared OOF cost is
    reported once. Per-profile times include decision and final refitting.
    The input estimator supplies classifiers, budgets, rankers, constraints
    and fold settings. This experiment varies the view and blend switches.
    """
    if type(estimator) is not JointViewClassifier:
        raise TypeError("Expected JointViewClassifier")
    start = time.monotonic()
    training = _prepare(estimator, X, y, groups, resampling_context, plan)
    if not any(not k.endswith("/full") for k in training.oof):
        raise ValueError("Comparison requires at least one usable reduced view")
    seconds = {"shared_oof": time.monotonic() - start}
    models = {}
    for key, (reduce, blend) in PROFILES.items():
        start = time.monotonic()
        model = clone(estimator).set_params(
            budgets=estimator.budgets if reduce else (), blend=blend
        )
        models[key] = model._finish(training)
        seconds[key] = time.monotonic() - start
    return models, seconds
