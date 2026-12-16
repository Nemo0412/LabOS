"""Module 2 core: causal SOP-position filter (explicit-duration HMM).

State = (SOP index j, seconds spent in j, arrived-by-skip flag). Filtering is
strictly causal: belief at t uses observations <= t (and human answers that
have arrived by t). Pieces:
  * hazard of leaving step j after d seconds: lognormal fit of that step type's
    cue-to-cue durations in the FineBio *training* trials;
  * on leaving j: go to j+1, or with small prob. eps skip to j+2 (deviation);
  * emission P(obs | step type): learned from perception outputs on a few
    training-split trials (calibration), Laplace-smoothed; falls back to the
    SOP compatibility table for step types without calibration data;
  * a human answer is hard evidence on the current step (and on the skip flag).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .protocols import COARSE_ACTIONS, COMPAT

D_MAX = 120  # seconds tracked explicitly; the last bin is absorbing with constant hazard


def _lognormal_hazard(durs: list[float], dt: float) -> np.ndarray:
    x = np.log(np.clip(np.asarray(durs or [10.0]), 0.5, None))
    mu, sd = float(x.mean()), max(0.35, float(x.std()))
    edges = np.arange(D_MAX + 1) * dt
    cdf = np.array([0.5 * (1 + math.erf((math.log(e) - mu) / (sd * math.sqrt(2)))) if e > 0 else 0.0 for e in edges])
    pmf = np.diff(cdf)
    surv = 1 - cdf[:-1]
    h = np.where(surv > 1e-9, pmf / np.maximum(surv, 1e-9), 0.5)
    h[-1] = max(h[-1], 0.05)
    return np.clip(h, 1e-4, 0.95)


class EmissionModel:
    def __init__(self, table: dict[str, dict[str, dict[str, float]]] | None = None):
        self.table = table or {}

    @classmethod
    def fit(cls, pairs: list[tuple[str, dict]], alpha: float = 1.0) -> "EmissionModel":
        """pairs: (gt step type, observation). Learns P(coarse|type) and P(step_guess|type)."""
        coarse_v = list(COARSE_ACTIONS)
        cnt = {"coarse": defaultdict(Counter), "guess": defaultdict(Counter)}
        guess_v = set()
        for ty, o in pairs:
            cnt["coarse"][ty][o.get("coarse_action")] += 1
            cnt["guess"][ty][o.get("step_guess")] += 1
            guess_v.add(o.get("step_guess"))
        table = {"coarse": {}, "guess": {}}
        for ty, c in cnt["coarse"].items():
            tot = sum(c.values()) + alpha * len(coarse_v)
            table["coarse"][ty] = {a: (c[a] + alpha) / tot for a in coarse_v}
        gv = sorted(g for g in guess_v if g)
        for ty, c in cnt["guess"].items():
            tot = sum(c.values()) + alpha * (len(gv) + 1)
            table["guess"][ty] = {g: (c[g] + alpha) / tot for g in gv}
            table["guess"][ty]["_other"] = alpha / tot
        return cls(table)

    def save(self, p: Path):
        p.write_text(json.dumps(self.table, indent=1))

    @classmethod
    def load(cls, p: Path) -> "EmissionModel":
        return cls(json.loads(p.read_text())) if p.exists() else cls()

    def likelihood(self, ty: str, o: dict, beta: float = 0.5) -> float:
        c = o.get("coarse_action")
        tc = self.table.get("coarse", {}).get(ty)
        if tc is not None:
            pc = tc.get(c, 1e-3)
        else:
            comp = COMPAT.get(ty, [])
            pc = 0.6 / max(1, len(comp)) if c in comp else 0.4 / max(1, len(COARSE_ACTIONS) - len(comp))
        tg = self.table.get("guess", {}).get(ty)
        pg = 1.0
        if tg is not None:
            g = o.get("step_guess")
            pg = tg.get(g, tg.get("_other", 1e-2))
        return pc * (pg ** beta)


class SOPFilter:
    def __init__(self, step_types: list[str], stats: dict, emis: EmissionModel, dt: float = 1.0,
                 eps_skip: float = 0.03, temper: float = 0.8):
        self.types = step_types
        self.N = len(step_types)
        self.dt = dt
        self.eps = eps_skip
        self.temper = temper
        self.emis = emis
        self.H = np.stack([_lognormal_hazard(stats.get(ty, {}).get("durs", []), dt) for ty in step_types])
        self.H[-1, :] = 1e-4  # the last step does not "leave" inside the filter
        self.b = np.zeros((self.N, D_MAX, 2))
        self.b[0, 0, 0] = 1.0
        self.started = False

    # -- prediction: one tick of time passes
    def predict(self):
        b, H = self.b, self.H
        nb = np.zeros_like(b)
        stay = b * (1 - H)[:, :, None]
        nb[:, 1:, :] += stay[:, :-1, :]
        nb[:, -1, :] += stay[:, -1, :]
        leave = (b * H[:, :, None]).sum(axis=(1, 2))  # per j
        for j in range(self.N - 1):
            if j + 2 < self.N:
                nb[j + 1, 0, 0] += leave[j] * (1 - self.eps)
                nb[j + 2, 0, 1] += leave[j] * self.eps
            else:
                nb[j + 1, 0, 0] += leave[j]
        self.b = nb / nb.sum()

    def update(self, o: dict):
        lik = np.array([self.emis.likelihood(ty, o) for ty in self.types]) ** self.temper
        self.b = self.b * lik[:, None, None]
        s = self.b.sum()
        self.b = self.b / s if s > 0 else np.full_like(self.b, 1.0 / self.b.size)

    def step(self, o: dict):
        if self.started:
            self.predict()
        self.started = True
        self.update(o)

    def observe_human(self, j: int, skipped: bool | None = None, min_index: int = 0):
        """Hard evidence: the person says they are on SOP step j now."""
        mask = np.zeros_like(self.b)
        mask[j] = 1.0
        if skipped is not None:
            mask[j, :, 1 - int(skipped)] = 0.0
        nb = self.b * mask
        if nb.sum() <= 1e-12:  # belief had no mass there: restart at j
            nb = np.zeros_like(self.b)
            nb[j, 0, int(bool(skipped))] = 1.0
        self.b = nb / nb.sum()

    # -- read-outs
    def p_index(self) -> np.ndarray:
        return self.b.sum(axis=(1, 2))

    def p_ge(self, j: int) -> float:
        return float(self.p_index()[j:].sum()) if j < self.N else 0.0

    def p_skip_at(self, j: int) -> float:
        pj = self.b[j].sum()
        return float(self.b[j, :, 1].sum() / pj) if pj > 1e-9 else 0.0

    def map_index(self) -> int:
        return int(self.p_index().argmax())

    def entropy(self) -> float:
        p = self.p_index()
        p = p[p > 1e-12]
        return float(-(p * np.log(p)).sum())
