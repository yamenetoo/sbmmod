"""Shared data types."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class Component:
    """A header/source group (e.g. foo.h + foo.cpp) -- the node of the graph."""
    id: str
    files: list = field(default_factory=list)
    is_main: bool = False
    generated: bool = False      # contains at least one generated file
    gen_only: bool = False       # only generated files
    header_only: bool = False
    loc: int = 0
    tags: dict = field(default_factory=dict)


@dataclass
class DepGraph:
    nodes: list                  # partitioned component ids
    A: sp.csr_matrix             # A[i, j] = weight of "i depends on j"
    index: dict
    edges: list                  # component-level edge records (dicts)
    main_deps: dict
    pruned_includes: list
    state_links: list
    hubs: list
    report: dict


@dataclass
class FitResult:
    tau: np.ndarray
    pi: np.ndarray
    omega: np.ndarray
    theta_out: np.ndarray
    theta_in: np.ndarray
    elbo: float
    n_iter: int
    converged: bool
    nonmonotone: int
    labels: np.ndarray
