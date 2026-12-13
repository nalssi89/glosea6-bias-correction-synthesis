"""Method combinations ("specs", §7 Stage 1): a method plus its options.

Text form, used in configs:  "M7 pool=w52 trend=lin space=sn k=1 sym=0 dq=0 match=infl"
  trend  none | lin            linear trend restoration (temperature only, §4.6)
  pool   none | w52            coefficient window: previous 52 weeks of issues (regression only, §4.5)
  space  cell | sn | all       coefficient pooling over South/North or the whole domain (§4.7)
  k      0 | 1 | 2             training window of adjacent issues (§4.5); sym=1 -> [-k, +k] (A only)
  dq     0 | 1                 precipitation dequantisation on the native grid (§5.3)
  match  none | infl | grp<n>  HCST spread restoration (temperature) / FCST group means of n (precipitation, §4.8)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import REGISTRY
from .base import Method
from .trend import Trended

KEYS = {"trend": "none", "pool": "none", "space": "cell", "k": 0, "sym": 0, "dq": 0, "match": "none"}


@dataclass(frozen=True)
class Spec:
    label: str
    code: str
    trend: str = "none"
    pool: str = "none"
    space: str = "cell"
    k: int = 0
    sym: int = 0
    dq: int = 0
    match: str = "none"
    extra: tuple = field(default_factory=tuple)      # other method options as (key, value) pairs

    @classmethod
    def parse(cls, label: str, text: str) -> "Spec":
        parts = text.split()
        kw, extra = {}, []
        for p in parts[1:]:
            k, v = p.split("=", 1)
            if k in KEYS:
                kw[k] = type(KEYS[k])(v) if not isinstance(KEYS[k], str) else v
            else:
                extra.append((k, v))
        return cls(label, parts[0], extra=tuple(extra), **kw)

    def text(self) -> str:
        s = [self.code] + [f"{k}={getattr(self, k)}" for k in KEYS if getattr(self, k) != KEYS[k]]
        return " ".join(s + [f"{k}={v}" for k, v in self.extra])

    def applies(self, var: str) -> bool:
        if self.trend != "none" and var != "t15m":
            return False
        if self.match == "infl" and var != "t15m":
            return False
        if self.match.startswith("grp") and var != "prcp":
            return False
        if self.dq and var != "prcp":
            return False
        return True

    @property
    def case_key(self) -> tuple:
        return (self.k, self.sym, self.dq)

    @property
    def pooled(self) -> bool:
        return self.pool != "none" or self.space != "cell"

    def build(self, var: str) -> Method:
        opts = dict(self.extra)
        if "fe" in opts:
            opts["fe"] = bool(int(opts["fe"]))
        m = REGISTRY[self.code](var, label=self.label, **opts)
        if self.pooled and type(m).param_coefs is Method.param_coefs:
            raise ValueError(f"{self.label}: {self.code} has no poolable coefficients")
        if self.trend == "lin":
            m = Trended(m, label=self.label)
        return m


def load_specs(mapping: dict) -> list[Spec]:
    return [Spec.parse(label, text) for label, text in mapping.items()]
