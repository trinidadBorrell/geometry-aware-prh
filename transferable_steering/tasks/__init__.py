"""
Steering tasks. A task supplies labelled prompts plus the concept structure the driver needs:

  labels / short_labels   concept names; node i of every graph is concept i
  answer_strings          one string per concept; its FIRST token is the token scored for that concept
  texts, answers          prompts and the concept id of each prompt's correct answer
  graph, graph_name       ground-truth concept adjacency (n, n) and its name ("ring", "chain", ...)
  layout                  (n, 2) node positions for the graph plots
  k                       ground-truth neighbours per node; the default K for mutual-kNN
  linear_groups           None -> linear baseline is the centroid difference c_tgt - c_src.
                          (neg_ids, pos_ids) -> linear baseline is ONE difference-of-means direction
                          mean(pos prompts) - mean(neg prompts), moved between the concepts' projections on it.
  positions               (n,) coordinate of each concept on its axis (months: 0..11; imdb: star value 1..10).
                          The evaluation measures distances and intended positions in these units.
  distance                distance(a, b) between coordinates, vectorised over numpy arrays (a, b may be fractional).
  periodic, period        True for a ring of length `period` (months: 12). Controls the intended position
                          (shortest signed arc vs straight line) and the behaviour-manifold spline (periodic vs open).
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Task:
    name: str
    labels: Sequence[str]
    short_labels: Sequence[str]
    answer_strings: Sequence[str]
    texts: Sequence[str]
    answers: Sequence[int]
    graph: np.ndarray
    graph_name: str
    layout: np.ndarray
    positions: np.ndarray
    distance: Callable[[np.ndarray, np.ndarray], np.ndarray]
    periodic: bool = False
    period: Optional[float] = None
    k: Optional[int] = None
    linear_groups: Optional[Tuple[Sequence[int], Sequence[int]]] = None

    def __post_init__(self):
        self.positions = np.asarray(self.positions, dtype=np.float64)
        assert len(self.positions) == len(self.labels), "one position per concept"
        assert not self.periodic or self.period is not None, "a periodic task needs a period"

    @property
    def n(self):
        return len(self.labels)

    def intended_position(self, xs, ys, fracs):
        """
        (P, S) coordinate a fraction f of the way from concept x to concept y: the shorter signed arc on a ring,
        a straight line otherwise. xs, ys: (P,) concept ids; fracs: (S,).
        """
        px, py = self.positions[np.asarray(xs)], self.positions[np.asarray(ys)]
        f = np.asarray(fracs, dtype=np.float64)[None, :]
        if self.periodic:
            T = self.period
            delta = np.mod(py - px + T / 2, T) - T / 2
            return np.mod(px[:, None] + f * delta[:, None], T)
        return px[:, None] + f * (py - px)[:, None]


def abs_distance(a, b):
    return np.abs(np.asarray(a) - np.asarray(b))


def circular_distance(period):
    def distance(a, b):
        d = np.mod(np.asarray(a) - np.asarray(b), period)
        return np.minimum(d, period - d)
    return distance


TASK_NAMES = ("months", "imdb")


def get_task(name, **kwargs):
    """Build a task by name. kwargs go to that task's get_task (e.g. imdb: data_dir, n_per_rating, ...)."""
    if name == "months":
        from tasks.months import get_task as build
    elif name == "imdb":
        from tasks.imdb import get_task as build
    else:
        raise ValueError(f"unknown task {name!r}; known: {', '.join(TASK_NAMES)}")
    return build(**kwargs)
