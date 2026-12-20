"""Explicit factory for decision-only controllers outside the default roster."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from ._control_inputs import DecisionClassifier
from .geometric import (
    AxisPrototypeClassifier,
    BoxPrototypeClassifier,
    CorrelationSignClassifier,
    IntervalVoteClassifier,
    SourceVoteClassifier,
)
from .optimization import ControlledLinearClassifier


class ClassifierControl(str, Enum):
    BOX = "box"
    SIGNS = "signs"
    AXIS = "axis"
    UNKNOWN_VOTES = "unknown_votes"
    DONOR = "donor"
    REPAIR = "repair"
    PROTECTED_STEP = "protected_step"
    PLANE = "plane"
    PROBES = "probes"
    PAIR_SQUARE = "pair_square"

    @property
    def requires_sources(self) -> bool:
        """Whether the default constructor needs training-source metadata."""
        return self in (
            self.BOX,
            self.DONOR,
            self.REPAIR,
            self.PROTECTED_STEP,
            self.PAIR_SQUARE,
        )


def make_classifier_control(
    method: ClassifierControl | str,
    *,
    planes: tuple[tuple[int, int], ...] | None = None,
    box_radius: Literal["deletion", "pooled"] | float | tuple[float, ...] = "deletion",
    max_iter: int = 20,
) -> DecisionClassifier:
    """Construct an unfitted opt-in, leaving the pipeline's candidate list untouched.

    Pass sources to fit for source-dependent controls. A fixed box_radius
    replaces the default deletion radius and requires no source identifiers.
    Planes describe an explicit input symmetry for axis and plane only.
    Use individual estimator constructors for other method-specific options.
    """
    choice = ClassifierControl(method)
    if choice == ClassifierControl.BOX:
        return BoxPrototypeClassifier(radius=box_radius)
    if choice == ClassifierControl.SIGNS:
        return CorrelationSignClassifier()
    if choice == ClassifierControl.AXIS:
        return AxisPrototypeClassifier(planes=planes)
    if choice == ClassifierControl.UNKNOWN_VOTES:
        return IntervalVoteClassifier()
    if choice == ClassifierControl.DONOR:
        return SourceVoteClassifier()
    return ControlledLinearClassifier(
        choice.value,
        planes=planes if choice == ClassifierControl.PLANE else None,
        max_iter=max_iter,
    )
