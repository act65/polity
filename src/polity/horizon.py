"""How far ahead one vote reaches, and how long it binds.

A ``Mechanism`` settles one question. Where questions come one after another, and what is worth doing next depends
on what follows, somebody also has to say how many of them one vote covers. Every polity does, usually without noticing: a
parliament elected for four years decides a whole bundle, and all of it is open again on election day. A
``Horizon`` answers three questions, whatever the mechanism:

* ``reach``: how many steps does one vote cover? With 1, nobody can say "this, but only if that follows".
* ``binds``: how many of them does it settle? The rest is only *meant*: it is on the next ballot, and can be voted down.
  1 is a rolling plan, and ``reach`` a term of office.
* ``agenda``: who writes the ballot? There are many plans, and somebody has to choose the few that are voted on.
    all (nobody: every plan is on it) | lot (voters drawn by lot each put one forward) | fitted (it is designed to lose
    little; see ``agenda.py``) | whatever you ``agenda.register``

A plan is an option like any other, so a ``Choice`` with ``horizon.size(n)`` options holds a slate of them, and every mechanism can
count it. With n ways on at every step::

    horizon = Horizon(reach=3, agenda="lot")
    polity = Polity(Schema(N, (Choice("way", horizon.size(n)),)), mechanism)
    queue = horizon.start()
    each round:
        if horizon.due(queue):                                       # under jit: compute both, and choose
            slate = horizon.slate(key, values, meant=queue.meant)
            ctx = polity.context(open={"way": slate.ok})
            ballot = sincere(key, polity, state, ctx, {"way": slate.worth(values)})
            ...decide, and pick the winner...
            queue = horizon.settle(queue, horizon.steps(slate, winner, n))
        step, queue = horizon.advance(queue)                         # -1: nothing was settled, and what happens is up to you

**Values.** ``values[k - 1]`` is f32[N, n^k]: what every plan of k steps is worth to each voter, -inf where there is no such plan. The
plans of k steps are in the order of ``plans(n, k)``. What a step means, and what a plan is worth, is up to you.

A ``Horizon`` is static, like a ``Mechanism``: changing it recompiles. ``Queue`` and ``Slate`` are pytrees of fixed shapes.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import NamedTuple

import jax.numpy as jnp

from . import agenda as agendas


def plans(n: int, k: int):
    """i32[n^k, k]: every plan of ``k`` steps with ``n`` ways on at each, the first step changing slowest."""
    return jnp.stack(jnp.unravel_index(jnp.arange(n ** k), (n,) * k), 1).astype(jnp.int32)


class Queue(NamedTuple):
    """What has been decided and not yet done. -1: nothing."""
    settled: jnp.ndarray       # i32[notice + reach]   the next steps, in order: these will happen
    meant: jnp.ndarray         # i32[reach]            what the last vote had in mind after them: these may


@dataclass(frozen=True)
class Horizon:
    reach: int = 1
    binds: int = 1
    agenda: str = "all"
    # --- the numbers. Each says which answers read it
    notice: int = 0            # steps always settled in advance: a vote is due once no more than these are left
    most: int = 5              # plans on a ballot (every agenda but "all")
    least: int = 3             # lot: if few have anything to put forward, the ballot is filled up to this many
    price: float = 0.0         # fitted: welfare each voter loses for every step named on the ballot they read

    def __post_init__(self):
        why = self.problem()
        if why:
            raise ValueError(why)

    def problem(self):
        """Why these answers don't go together, or None."""
        if self.agenda not in agendas.WRITERS:
            return f"Unknown agenda {self.agenda!r}."
        if self.reach < 1 or not 1 <= self.binds <= self.reach:
            return "A vote settles at least one step, and no more than it covers."
        if self.notice < 0 or self.most < 2 or not 0 <= self.least <= self.most:
            return "A ballot needs at least two plans on it, and notice can't be negative."
        if self.agenda == "fitted" and self.reach == 1:
            return "One step leaves nothing to fit: put every option on the ballot."
        return None

    # ------------------------------------------------------------- the ballot

    def size(self, n: int) -> int:
        """How many options the ``Choice`` that holds the slate needs, with ``n`` ways on at every step."""
        return n ** self.reach if self.agenda == "all" else min(self.most, n ** self.reach)

    def slate(self, key, values, present=None, meant=None, fill=None) -> agendas.Slate:
        """What is on the ballot.

        present  bool[N]             who has a say in what is on it (everybody)
        meant    i32[reach]          ``Queue.meant``: a plan that carries on with it stays on the ballot
        fill     f32[n^reach]        which plans to add if voters put forward too few, best first"""
        N, n = values[0].shape
        if len(values) != self.reach or any(v.shape != (N, n ** (k + 1)) for k, v in enumerate(values)):
            raise ValueError(f"needs the worth of every plan of 1 to {self.reach} steps: f32[N, n], f32[N, n^2], ...")
        present = jnp.ones(N, bool) if present is None else present
        fill = jnp.zeros(n ** self.reach) if fill is None else fill
        meant = jnp.full(self.reach, -1, jnp.int32) if meant is None else meant
        carries_on = ((plans(n, self.reach) == meant) | (meant < 0)).all(1) & (meant[0] >= 0)
        return agendas.WRITERS[self.agenda](self, key, values, present, carries_on, fill)

    def steps(self, slate: agendas.Slate, winner, n: int):
        """i32[reach]: the steps of the plan that won, -1 after its end; all -1 if nobody decided (``winner`` -1)."""
        at, out = slate.at[jnp.maximum(winner, 0)], jnp.full(self.reach, -1, jnp.int32)
        for k in range(1, self.reach + 1):
            row = plans(n, k)[jnp.minimum(at, n ** k - 1)]
            out = jnp.where(slate.length == k, jnp.pad(row, (0, self.reach - k), constant_values=-1), out)
        return jnp.where(winner >= 0, out, -1)

    # ------------------------------------------------------------- the commitment

    def start(self) -> Queue:
        """Nothing settled, and nothing meant."""
        return Queue(jnp.full(self.notice + self.reach, -1, jnp.int32), jnp.full(self.reach, -1, jnp.int32))

    def due(self, queue: Queue):
        """Is it time for a vote?"""
        return (queue.settled >= 0).sum() <= self.notice

    def settle(self, queue: Queue, steps) -> Queue:
        """After a vote: the first ``binds`` steps go on the end of what is settled, and the rest is meant. Without a decision nothing
        is settled or meant. What is settled is never taken back, so where no vote is due this does nothing."""
        k, due = (queue.settled >= 0).sum(), self.due(queue)
        i = jnp.arange(self.notice + self.reach) - k
        new = jnp.where((i >= 0) & (i < self.binds), steps[jnp.clip(i, 0, self.reach - 1)], queue.settled)
        meant = jnp.concatenate([steps[self.binds:], jnp.full(self.binds, -1, jnp.int32)])
        return Queue(jnp.where(due, new, queue.settled), jnp.where(due, meant, queue.meant))

    def advance(self, queue: Queue):
        """(the next step, or -1; the queue without it)"""
        return queue.settled[0], queue._replace(settled=jnp.append(queue.settled[1:], jnp.int32(-1)))


def horizons(reach: int = 3, agendas_=("all", "lot", "fitted"), **numbers):
    """Every horizon up to ``reach`` that works, in a fixed order. With ``legal()``, the design space."""
    out = []
    for r, a in itertools.product(range(1, reach + 1), agendas_):
        if not (a == "fitted" and r == 1):
            out += [Horizon(r, b, a, **numbers) for b in range(1, r + 1)]
    return tuple(out)


# Named horizons, each three steps long where that is a matter of taste.
HORIZONS = {
    "step": Horizon(),                                      # one question at a time
    "rolling": Horizon(reach=3, binds=1, agenda="lot"),
    "term": Horizon(reach=3, binds=3, agenda="lot"),
    "fitted": Horizon(reach=3, binds=3, agenda="fitted", price=0.005),
}
