"""Who writes the ballot? Ways to choose the few plans that are voted on out of the many there are.

A writer is ``(horizon, key, values, present, carries_on, fill) -> Slate``, with the arguments of ``Horizon.slate``, except that
``carries_on`` bool[n^reach] says which plans go on with what was meant last time. ``WRITERS`` says which answer to
``Horizon.agenda`` is which writer; ``register`` adds one of your own. Nothing else in the library needs to know.

Whoever writes the ballot has power over the result, so a writer should say what it leaves off and why.
"""
from __future__ import annotations

import itertools
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Slate(NamedTuple):
    """The plans on a ballot, all of one length. M: ``Horizon.size(n)``."""
    at: jnp.ndarray            # i32[M]    which plan: its place in ``plans(n, length)``
    length: jnp.ndarray        # i32       how many steps each covers
    ok: jnp.ndarray            # bool[M]   False: an empty line
    by: jnp.ndarray            # i32[M]    the voter who put it forward (-1: nobody did)
    kept: jnp.ndarray          # bool[M]   there because it carries on with what was meant last time

    def worth(self, values):
        """f32[N, M]: what each plan on the ballot is worth to each voter, -inf for an empty line."""
        v = jnp.stack([x[:, jnp.minimum(self.at, x.shape[1] - 1)] for x in values])[self.length - 1]
        return jnp.where(self.ok, v, -jnp.inf)


def _exists(values):
    return (values > -jnp.inf).any(0)


def everything(horizon, key, values, present, carries_on, fill) -> Slate:
    """Every plan there is. Nothing is left off, and the list is n^reach long."""
    P = values[-1].shape[1]
    ok = _exists(values[-1])
    return Slate(jnp.arange(P, dtype=jnp.int32), jnp.int32(horizon.reach), ok, jnp.full(P, -1, jnp.int32), carries_on & ok)


def by_lot(horizon, key, values, present, carries_on, fill) -> Slate:
    """Voters are drawn by lot, and each puts forward the plan that suits them best, until the ballot is full. One plan that carries on with
    what was meant last time is always on it. With fewer than ``least`` plans the best by ``fill`` are added.
    A plan that many want is likelier to be drawn; what nobody has first is left off."""
    v = values[-1]
    N, P = v.shape
    M, ok = horizon.size(values[0].shape[1]), _exists(v)
    best = jnp.where(ok, v, -jnp.inf).argmax(1)
    lot = jnp.where(present & ok.any(), jax.random.uniform(key, (N,)), jnp.inf)
    drawn = jnp.full(P, jnp.inf).at[best].min(lot)                              # when each plan is first put forward
    keep = carries_on & ok
    keep = keep & (jnp.arange(P) == jnp.where(keep, fill, -jnp.inf).argmax())
    drawn = jnp.where(keep, -1.0, drawn)
    spare = 2.0 + jnp.argsort(jnp.argsort(jnp.where(ok, -fill, jnp.inf)))        # after everybody's lot
    turn = jnp.where(jnp.isfinite(drawn), drawn, jnp.where(ok, spare, jnp.inf))
    at = jnp.argsort(turn)[:M]
    wanted = jnp.isfinite(drawn[at])
    by = jnp.where(best == at[:, None], lot, jnp.inf).argmin(1)
    return Slate(at.astype(jnp.int32), jnp.int32(horizon.reach), wanted | jnp.isfinite(turn[at]) & (jnp.arange(M) < horizon.least),
                 jnp.where(wanted & ~keep[at], by, -1).astype(jnp.int32), keep[at])


def _splits(reach):
    """Every way to split so many steps into questions, asked one after another."""
    return sorted(s for k in range(1, reach + 1) for s in itertools.product(range(1, reach + 1), repeat=k) if sum(s) == reach)


def fitted(horizon, key, values, present, carries_on, fill) -> Slate:
    """The ballot that suits these voters, after "Ballot Structure from the Preference-Dependency Graph" (Telfar 2026).

    The next ``reach`` steps are issues coupled in a chain. A ballot splits them into questions, asked one after another, and offers the most
    demanded answers to each: its menu. Splitting loses whatever only makes sense together, a short menu loses what is left off
    it, and every step named costs its readers ``price``. Of all splits and menus, the one that loses least by all of that is chosen, and
    of two as good, the one that settles less at once. Only its first question is asked now: the rest is designed again for whoever is there then.

    Only the last question's menu may be cut below ``most``. Leaving answers off an earlier one steers the later ones, and a designer that is told
    to lose little learns to do just that. ``values`` should be what people want today: a ballot designed from what they usually
    want can be worse than none. ``carries_on`` and ``fill`` aren't read."""
    n, R, most = values[0].shape[1], horizon.reach, horizon.most
    M, readers = horizon.size(n), present.sum()

    def menu(prefix, before, steps):
        """(plans that go on from ``prefix``, their total worth), most demanded first."""
        at = prefix * n ** steps + jnp.arange(n ** steps)
        v = values[before + steps - 1][:, at]
        ok = _exists(v)
        total = jnp.where(ok, jnp.where(present[:, None], v, 0.0).sum(0), -jnp.inf)
        demand = jnp.zeros(n ** steps, jnp.int32).at[v.argmax(1)].add(present)
        order = jnp.lexsort((-total, -demand))[:most]
        return at[order], total[order]

    def pad(x, value):
        return jnp.pad(x[:M], (0, max(0, M - len(x))), constant_values=value)

    lost, length, slates, totals = [], [], [], []
    for split in _splits(R):
        prefix, before, named = 0, 0, 0
        for i, steps in enumerate(split):
            at, total = menu(prefix, before, steps)
            if i == 0:
                first = at, total
            if i < len(split) - 1:
                prefix, before, named = at[total.argmax()], before + steps, named + steps * (total > -jnp.inf).sum()
        full = len(at)
        for size in range(min(2, full), full + 1) if split[-1] > 1 else [full]:
            lost.append(-total[:size].max() + readers * horizon.price * (named + split[-1] * (total[:size] > -jnp.inf).sum()))
            length.append(split[0])
            cut = size if len(split) == 1 else len(first[0])
            slates.append(pad(first[0][:cut], 0))
            totals.append(pad(first[1][:cut], -jnp.inf))
    lost = jnp.stack(lost)
    i = (lost <= lost.min() + 1e-5 * (1 + jnp.abs(lost.min()))).argmax()         # the first of those as good as each other
    return Slate(jnp.stack(slates)[i].astype(jnp.int32), jnp.array(length, jnp.int32)[i], jnp.stack(totals)[i] > -jnp.inf,
                 jnp.full(M, -1, jnp.int32), jnp.zeros(M, bool))


WRITERS = {"all": everything, "lot": by_lot, "fitted": fitted}


def register(name: str, writer):
    """Make ``writer`` available as ``Horizon(agenda=name)``. A name can't be given a second meaning."""
    if name in WRITERS:
        raise ValueError(f"there is already an agenda called {name!r}")
    WRITERS[name] = writer
