"""Optional multi-omics integration helpers centered on DIABLO-style multi-block PLS and MINT-style study-aware integration in the sense of [Singh et al. 2019](https://doi.org/10.1093/bioinformatics/bty1054) and [Rohart et al. 2017](https://doi.org/10.1186/s12859-017-1553-8)."""

from .integration import *  # noqa: F401,F403
from .cooperative import CooperativeRidgeClassifier  # noqa: F401
from .ipf import BlockPenaltyLogisticClassifier  # noqa: F401
