"""Training-only feature views and paired probability reporting for frozen models."""
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .mitra import MITRA_MAX_CLASSES, MITRA_MAX_FEATURES, MITRA_MAX_ROWS
from .tabiclv2 import TABICLV2_PUBLISHED_MAX_FEATURES, TABICLV2_PUBLISHED_MAX_TRAIN_ROWS, TABICLV2_PUBLISHED_MIN_TRAIN_ROWS


def eligibility(model, n_rows, n_classes, n_features):
    if min(n_rows, n_classes) < 2 or n_features < 1:
        return "insufficient_training_data"
    if model == "mitra_v2":
        return ("mitra_shape_limit" if n_rows > MITRA_MAX_ROWS or n_classes > MITRA_MAX_CLASSES
                or n_features > MITRA_MAX_FEATURES else None)
    if model not in {"tabiclv2", "tabiclv2_small_n"}:
        raise ValueError(f"Unknown frozen model {model}")
    if n_features > TABICLV2_PUBLISHED_MAX_FEATURES or n_rows > TABICLV2_PUBLISHED_MAX_TRAIN_ROWS:
        return "tabicl_shape_limit"
    if model == "tabiclv2" and n_rows < TABICLV2_PUBLISHED_MIN_TRAIN_ROWS:
        return "below_published_300"
    if model == "tabiclv2_small_n" and n_rows >= TABICLV2_PUBLISHED_MIN_TRAIN_ROWS:
        return "outside_small_n"
    return None


def feature_views(raw_train, y_train, raw_query, selected_width, seed):
    """Make one width-matched random control and three half-overlapping views per width."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scal = StandardScaler()
    train = scal.fit_transform(imputer.fit_transform(raw_train)).astype(np.float32)
    query = scal.transform(imputer.transform(raw_query)).astype(np.float32)
    p = train.shape[1]
    if not 1 <= selected_width <= p:
        raise ValueError("Selected width cannot be matched in the raw input space")
    columns = {"label_agnostic": [np.random.default_rng(seed).choice(p, selected_width, replace=False)]}
    scores = f_classif(train, y_train)[0]
    ranked = np.argsort(-np.nan_to_num(scores, nan=-np.inf), kind="stable")
    for width in (128, 256):
        if p >= 2 * width:
            columns[f"subspace_{width}"] = [ranked[offset:offset + width]
                                             for offset in (0, width // 2, width)]
    return {name: [(indices, train[:, indices], query[:, indices]) for indices in parts]
            for name, parts in columns.items()}


def aligned_probabilities(estimator, X, class_order):
    classes = np.asarray(estimator.classes_)
    if set(classes.tolist()) != set(class_order.tolist()):
        raise ValueError("Classifier class set does not match evaluation classes")
    indices = [int(np.flatnonzero(classes == label)[0]) for label in class_order]
    values = np.asarray(estimator.predict_proba(X), dtype=float)
    if (values.shape != (len(X), len(classes)) or not np.isfinite(values).all()
            or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError("Invalid class probabilities")
    return values[:, indices]
