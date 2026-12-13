"""Splitting a stage's work over the tasks of a Slurm job array.

``measure`` works year by year: a run too long for one job is split by
year over the tasks of a job array. Task *i* of *N* takes every N-th year,
counting from the i-th (round-robin, ``task_share``), so each task gets an
even mix of the early, small corpora and the late, large ones and the
tasks finish together. Each task is an ordinary run of the stage on its
years, writing into the same output directory.

``train`` is split the same way one level down: its unit is a year's
corpus resample with the models fitted to it, so the list shared out
round-robin is every year's resamples in year order. Each resample has a
corpus file of its own, so nothing is written twice, and a year's record
is written by whichever task finds all the year's models on disk.

``tune`` trains many models on few years, so its array is split by model
(``task_chunk``): the search's models, in year order, are cut into as many
runs as there are tasks, of about equal cost. A run of neighbours needs
few years' corpora, and with as many tasks as models each task trains one.
What joins several models (a cell's scores for a year, a year-pair score)
is written by whichever task finds them all on disk.

A task learns its index and the count from the stage's ``array_task`` and
``array_count`` settings, which the batch script sets from Slurm's
``$SLURM_ARRAY_TASK_ID`` and ``$SLURM_ARRAY_TASK_COUNT``; a script written
by hand can leave them to the environment. A run with neither is the whole
range in one job.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, TypeVar

__all__ = ["ArrayTask", "array_task", "task_share", "task_chunk"]

T = TypeVar("T")


@dataclass(frozen=True)
class ArrayTask:
    index: int        # 0-based
    count: int

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"array_count must be at least 1, not {self.count}")
        if not 0 <= self.index < self.count:
            raise ValueError(f"array_task {self.index} is not one of the {self.count} tasks (0 to {self.count - 1})")

    @property
    def label(self) -> str:
        """``task 3 of 8`` (1-based for people)."""
        return f"task {self.index + 1} of {self.count}"

    @property
    def suffix(self) -> str:
        """``t3`` for file and directory names."""
        return f"t{self.index}"


def array_task(task: Optional[int] = None, count: Optional[int] = None) -> Optional[ArrayTask]:
    """The task this run is, from the settings when given, else from Slurm's
    environment, else None (not an array: the whole range). A count of 1
    is not an array either."""
    if task is None and count is None:
        env_task = os.environ.get("SLURM_ARRAY_TASK_ID")
        env_count = os.environ.get("SLURM_ARRAY_TASK_COUNT")
        if not (env_task and env_count and env_task.lstrip("-").isdigit() and env_count.isdigit()):
            return None
        task, count = int(env_task), int(env_count)
    if task is None or count is None:
        raise ValueError("array_task and array_count go together: set both or neither")
    task, count = int(task), int(count)
    if count == 1 and task == 0:
        return None
    return ArrayTask(task, count)


def task_share(items: Sequence[T], task: Optional[ArrayTask]) -> List[T]:
    """The items this task works on: every ``count``-th one from ``index``
    (round-robin), or all of them when there is no array. A task past the
    end of a short list gets nothing, and should say so and stop."""
    if task is None:
        return list(items)
    return list(items)[task.index::task.count]



def task_chunk(items: Sequence[T], task: Optional[ArrayTask],
               cost: Optional[Callable[[T], float]] = None) -> List[T]:
    """The items this task works on when the list is cut into ``count``
    runs of neighbours of about equal ``cost`` (each item 1 without it), or
    all of them when there is no array. Every task gets an item while
    there are as many items as tasks; with fewer, the first tasks get one
    each and the rest nothing. The cut depends on the list and the count
    alone, so every task of an array agrees on it."""
    items = list(items)
    if task is None:
        return items
    costs = [max(float(cost(x)), 0.0) if cost else 1.0 for x in items]
    start, remaining = 0, sum(costs)
    for k in range(task.count):
        tasks_left = task.count - k
        if tasks_left == 1:
            end = len(items)
        else:
            # at least one item, and one left for each later task where there are enough
            last = max(start + 1, len(items) - (tasks_left - 1))
            target, taken, end = remaining / tasks_left, 0.0, start
            while end < min(last, len(items)) and (end == start or taken + costs[end] / 2 <= target):
                taken += costs[end]
                end += 1
        if k == task.index:
            return items[start:end]
        remaining -= sum(costs[start:end])
        start = end
    return []
