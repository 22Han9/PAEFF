"""PAEFF: Progressive Adaptive EEG-fNIRS Fusion Framework."""

from .adaptation import (
    AMAMixup,
    BranchDomainClassifier,
    GradientReversalLayer,
    PBDAScheduler,
    grad_reverse,
    pbda_domain_loss,
)
from .model import PAEFF

__all__ = [
    "PAEFF",
    "AMAMixup",
    "BranchDomainClassifier",
    "GradientReversalLayer",
    "PBDAScheduler",
    "grad_reverse",
    "pbda_domain_loss",
]
