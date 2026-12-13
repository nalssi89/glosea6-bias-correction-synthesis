"""Method registry (§5.2): M0–M8 and M10. M9 (ML post-processing) is conditional and not implemented."""
from .combine import M10Combine
from .classic import M0Raw, M1MeanBias, M2MVA, M5DQM
from .emos import M8EMOS
from .quantile import M3EmpiricalQM, M4ParametricQM, M6QDM
from .regression import M7Regression

REGISTRY = {c.code: c for c in (M0Raw, M1MeanBias, M2MVA, M3EmpiricalQM, M4ParametricQM, M5DQM, M6QDM,
                                 M7Regression, M8EMOS, M10Combine)}


def get(code: str, var: str, **options):
    if code not in REGISTRY:
        raise KeyError(f"method {code} is not implemented (available: {sorted(REGISTRY)})")
    return REGISTRY[code](var, **options)
