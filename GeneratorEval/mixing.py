"""Mixed-generator corpora: pool cached synthetic panels from several generators (option A).

Mixes are defined by generator family, not chosen by searching test scores. One exception:
MIX-noHH was added after the QUICK run showed HH's random mean breaks hurting its prior/mdi_mcs/nre
corpora, so it is test-informed. By default a mix has as many panels as a single-generator corpus,
split as evenly as possible across its members (the remainder goes to randomly chosen members), so a
gain over the singles reflects diversity rather than a larger corpus.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

UNIVARIATE = ("ARMA", "ARMA-GARCH", "ARMA-SV", "RS-OU")
MULTIVARIATE = ("DFM", "DFM-GARCH", "DFM-SV", "BVAR", "BVAR-SV", "HH")

MIXES: dict[str, tuple[str, ...]] = {
    "MIX-all": UNIVARIATE + MULTIVARIATE,
    "MIX-noHH": UNIVARIATE + MULTIVARIATE[:-1],   # test-informed: added after seeing HH's QUICK scores
    "MIX-multi": MULTIVARIATE,   # generators that model links between series
    "MIX-uni": UNIVARIATE,       # each series generated on its own
}


@dataclass(frozen=True)
class Mix:
    """Pooled panels (n, T, k), the generator each panel came from, and members with no corpus."""

    panels: np.ndarray
    sources: tuple[str, ...]
    skipped: tuple[str, ...]


def _shares(n_panels: int, n_members: int, rng: np.random.Generator) -> np.ndarray:
    """Split n_panels as evenly as possible; the remainder goes to randomly chosen members."""
    shares = np.full(n_members, n_panels // n_members)
    shares[rng.choice(n_members, size=n_panels % n_members, replace=False)] += 1
    return shares


def _check(corpora: Mapping[str, np.ndarray | None], names: Sequence[str]) -> list[str]:
    """Validate the request; return the members that have a corpus."""
    if not names:
        raise ValueError("a mix needs at least one generator")
    if len(set(names)) < len(names):
        raise ValueError(f"duplicate generators in {list(names)}")
    unknown = [name for name in names if name not in corpora]
    if unknown:
        raise ValueError(f"unknown generators: {unknown}")
    available = [name for name in names if corpora[name] is not None]
    if not available:
        raise ValueError(f"no corpus for any of {list(names)}")
    shapes = {np.shape(corpora[name])[1:] for name in available}
    if len(shapes) > 1:
        raise ValueError(f"panels have different shapes: {sorted(shapes)}")
    return available


def mix_panels(corpora: Mapping[str, np.ndarray | None], names: Sequence[str],
               n_panels: int | None, seed: int) -> Mix:
    """Pool whole panels from the named generators' corpora (each (R, T, k), or None if missing).

    n_panels=None keeps every panel (the full pool); otherwise each member contributes an equal
    share, drawn without replacement. The result is a new array; the inputs are never modified.
    """
    available = _check(corpora, names)
    skipped = tuple(name for name in names if name not in available)
    if n_panels is None:
        chosen = {name: np.arange(len(corpora[name])) for name in available}
    else:
        if n_panels < 1:
            raise ValueError(f"n_panels must be at least 1, got {n_panels}")
        if n_panels < len(available):
            raise ValueError(f"{n_panels} panels cannot give at least one panel per member ({len(available)})")
        rng = np.random.default_rng(seed)
        chosen = {}
        for name, share in zip(available, _shares(n_panels, len(available), rng)):
            size = len(corpora[name])
            if share > size:
                raise ValueError(f"{name} has only {size} panels; {share} requested")
            chosen[name] = np.sort(rng.choice(size, size=share, replace=False))
    panels = np.concatenate([np.asarray(corpora[name])[idx] for name, idx in chosen.items()])
    sources = tuple(name for name, idx in chosen.items() for _ in idx)
    return Mix(panels=panels, sources=sources, skipped=skipped)
