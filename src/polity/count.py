"""Ways to count a ballot on one choice. Pure functions of ``(r, w, ok)``:

    r   i32[N, D]  ballots: higher means better, 0 means no opinion
    w   f32[N]     each ballot's weight
    ok  bool[D]    options that are open

Each returns support f32[D]: the winner has the most, and all zeros means that
nobody expressed anything (so the choice is still open).

``COUNTERS`` says which rule settles which (count, ballot) pair; ``register`` adds one of your
own, and a ``Mechanism`` can then name it. Nothing else in the library needs to know.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def tally_sum(r, w, ok):
    """Plurality, approval, score and signed votes are the same sum over different ballots."""
    return (w @ r.astype(jnp.float32)) * ok


def pairwise(r, w, ok):
    """prefer[d, e]: the weight of ballots that put d strictly above e."""
    above = (r[:, :, None] > r[:, None, :]).astype(jnp.float32)
    return jnp.einsum("n,nde->de", w, above) * ok[:, None] * ok[None, :]


def borda(r, w, ok):
    """A ballot gives each option one point per option ranked below it."""
    return pairwise(r, w, ok).sum(1)


def first_preferences(r, w, alive):
    """Each ballot counts for its best surviving option (split between equals)."""
    r = jnp.where(alive, r, 0)
    top = (r == r.max(1, keepdims=True)) & (r > 0)
    return w @ (top / jnp.maximum(top.sum(1, keepdims=True), 1))


def irv(key, r, w, ok):
    """Hare / instant run-off: drop the option with the fewest first preferences, transfer,
    repeat. Support is the round an option survived to; ties for last are broken by lot."""
    D = r.shape[1]
    lot = jax.random.uniform(key, (D,), maxval=1e-3)

    def body(i, carry):
        alive, support = carry
        more = alive.sum() > 1
        votes = first_preferences(r, w, alive) + lot
        last = jnp.argmin(jnp.where(alive, votes, jnp.inf))
        support = support.at[last].set(jnp.where(more, i + 1.0, support[last]))
        return alive.at[last].set(alive[last] & ~more), support

    alive, support = jax.lax.fori_loop(0, D - 1, body, (ok, jnp.zeros(D)))
    return jnp.where(alive, D + 0.0, support) * ((r * ok).sum() > 0)


def schulze(r, w, ok):
    """Condorcet, with cycles resolved by the strongest beatpaths (Schulze 2011).
    Support is the number of options beaten; an undominated option always has the most."""
    D = r.shape[1]
    p = pairwise(r, w, ok)
    p = jnp.where(p > p.T, p, 0.0)

    def body(k, p):
        return jnp.maximum(p, jnp.minimum(p[:, k][:, None], p[k, :][None, :]))

    p = jax.lax.fori_loop(0, D, body, p)
    return ((p > p.T) & ok[:, None] & ok[None, :]).sum(1).astype(jnp.float32)


def median(r, w, ok):
    """Majority judgement: the best (lower) median grade wins. Silence about an option is a 0.
    Equal medians are split by how much more of the vote is above it than below."""
    cast = w * ((r * ok) > 0).any(1)
    total = jnp.maximum(cast.sum(), 1e-9)
    grade = jnp.arange(6)
    at_least = (cast @ (r[:, :, None] >= grade).astype(jnp.float32).reshape(r.shape[0], -1)).reshape(-1, 6)
    med = ((at_least > total / 2) * grade).max(1)
    above, below = cast @ (r > med).astype(jnp.float32), cast @ (r < med).astype(jnp.float32)
    return (1.0 + med + 0.49 * (above - below) / total) * ok * (cast.sum() > 0)


def star(r, w, ok):
    """Score, then an automatic run-off between the two best."""
    s = tally_sum(r, w, ok)
    if r.shape[1] < 2:
        return s
    top, idx = jax.lax.top_k(jnp.where(ok, s, -1.0), 2)
    p = pairwise(r, w, ok)
    a, b = idx[0], idx[1]
    b_wins = (p[b, a] > p[a, b]) & (top[1] > 0)
    return jnp.where(b_wins, s.at[b].set(top[0] + 0.5), s)


def lottery(key, r, w, ok):
    """Draw one ballot (by weight) from those that name an option; it decides."""
    cast = w * ((r * ok) > 0).any(1)
    i = jax.random.categorical(key, jnp.log(jnp.maximum(cast, 1e-12)))
    return (r[i] * ok).astype(jnp.float32) * (cast.sum() > 0)


def market_price(q, prior, depth):
    """LMSR price of a claim that pays its metric in [0, 1], after net demand q."""
    return jax.nn.sigmoid(jnp.log(prior / (1 - prior)) + q / depth)


def equal_shares(approve, w, cost, budget):
    """Method of Equal Shares (Peters, Pierczyński & Skowron 2021) for equal-cost projects.

    Everyone holds an equal share of the budget. Repeatedly buy the project whose
    supporters can pay for it with the smallest maximum payment rho, where each
    supporter pays min(rho, what they have left). Returns f32[P]: 0 if not bought,
    otherwise higher for projects bought earlier."""
    N, P = approve.shape
    have = budget * w / jnp.maximum(w.sum(), 1e-9)

    def rho(have):
        b = jnp.where(approve, have[:, None], jnp.inf)
        b = jnp.sort(b, axis=0)                                  # supporters first, poorest first
        n_sup = approve.sum(0)
        k = jnp.arange(N)[:, None]
        paid = jnp.concatenate([jnp.zeros((1, P)), jnp.cumsum(jnp.where(jnp.isinf(b), 0, b), 0)[:-1]])
        left = n_sup[None, :] - k
        r = (cost - paid) / jnp.maximum(left, 1)                 # the k poorest pay all they have
        good = (left > 0) & (r <= b + 1e-6)
        first = jnp.argmax(good, axis=0)                         # the first k that works: later ones
        r = jnp.maximum(r[first, jnp.arange(P)], 0.0)            # would overcharge the poorest
        return jnp.where(good.any(0), r, jnp.inf)

    def body(i, carry):
        have, got = carry
        r = jnp.where(got > 0, jnp.inf, rho(have))
        p = jnp.argmin(r)
        can = jnp.isfinite(r[p])
        pay = jnp.where(approve[:, p], jnp.minimum(have, jnp.where(can, r[p], 0.0)), 0.0) * can
        return have - pay, got.at[p].set(jnp.where(can, P - i + 0.0, got[p]))

    _, got = jax.lax.fori_loop(0, P, body, (have, jnp.zeros(P)))
    return got


def eat(r, w, ok, capacity):
    """Everyone eats their worst surviving option at the same speed (heavier ballots eat faster)
    until all the capacity is gone; support is the round an option was finished in. Options level
    at the bottom of a ballot (those it left out, say) are eaten together, each at a share of the speed.

    SimultaneousVeto of Kizilkaya & Kempe (2023), with the weights ``w`` on voters and
    ``capacity`` on options. Options finished in the last round are tied."""
    D = r.shape[1]
    w = w * ((r * ok) > 0).any(1)
    w = w / jnp.maximum(w.sum(), 1e-9)
    left = capacity * ok / jnp.maximum((capacity * ok).sum(), 1e-9)
    eps = 2e-6                                       # float32: good for about 1e5 voters

    def body(i, carry):
        alive, left, support = carry
        worst = jnp.where(alive, r, jnp.iinfo(jnp.int32).max).min(1, keepdims=True)
        bottom = alive & (r == worst)
        speed = w @ (bottom / jnp.maximum(bottom.sum(1, keepdims=True), 1))
        time = jnp.where(alive & (speed > 0), left / jnp.maximum(speed, 1e-12), jnp.inf)
        left = left - jnp.where(alive.any(), time.min(), 0.0) * speed
        gone = alive & (speed > 0) & (left <= eps)
        gone = jnp.where((left * alive).sum() <= eps, alive, gone)       # time is up: the rest are tied
        return alive & ~gone, left, jnp.where(gone, i + 1.0, support)

    _, _, support = jax.lax.fori_loop(0, D, body, (ok, left, jnp.zeros(D)))
    return support * ok * (w.sum() > 0)


def veto(r, w, ok):
    """Veto by consumption (Ianovski & Kondratev 2021): every option is equally big. The winner is
    in the proportional veto core (Moulin 1981), so a group with a share s of the vote can keep out
    any s of the options that it agrees are the worst."""
    return eat(r, w, ok, jnp.ones(r.shape[1]))


def plurality_veto(r, w, ok):
    """The same, but an option is as big as its share of first preferences (Kizilkaya & Kempe 2023).
    No deterministic rule on rankings has a better worst case for total distance to the voters: 3."""
    return eat(r, w, ok, first_preferences(r, w, ok))


def split_cycle(r, w, ok):
    """Condorcet, dropping the weakest win of every cycle (Holliday & Pacuit 2023): a beats b if its
    margin is bigger than the strongest chain of wins leading back from b to a. Everything unbeaten is
    tied for first, so near-ties are settled by lot more often than under Schulze's method."""
    p = pairwise(r, w, ok)
    margin = jnp.maximum(p - p.T, 0.0)

    def body(k, s):
        return jnp.maximum(s, jnp.minimum(s[:, k][:, None], s[k, :][None, :]))

    chain = jax.lax.fori_loop(0, r.shape[1], body, margin)
    beaten = ((margin > 0) & (margin > chain.T)).any(0)
    return (2.0 - beaten) * ok * (((r * ok) > 0).any(1) @ w > 0)


# ------------------------------------------------------------- which rule settles which ballot

def _plain(f):
    return lambda key, r, w, ok: f(r, w, ok)


COUNTERS = {(count, ballot): f for f, count, ballots in (
    (_plain(tally_sum), "most", ("single", "approval", "signed", "score", "standing")),
    (_plain(borda), "most", ("ranked",)),
    (irv, "runoff", ("ranked",)), (_plain(star), "runoff", ("score",)),
    (_plain(schulze), "pairwise", ("ranked", "score")),
    (_plain(median), "median", ("score",)),
    (lottery, "lottery", ("single", "approval", "ranked")),
    # --- not in ``mechanism.OPTIONS``: ask for these by name
    (_plain(veto), "veto", ("ranked", "score")),
    (_plain(plurality_veto), "plurality_veto", ("ranked", "score")),
    (_plain(split_cycle), "split_cycle", ("ranked", "score")),
) for ballot in ballots}


def register(name: str, ballots, rule):
    """Make ``rule(key, r, w, ok) -> support`` available as ``Mechanism(count=name)`` on these kinds
    of ballot. Register before you build the ``Polity``; a name can't be given a second meaning."""
    ballots = (ballots,) if isinstance(ballots, str) else tuple(ballots)
    for ballot in ballots:
        if (name, ballot) in COUNTERS or (name, ballot) == ("most", "market"):
            raise ValueError(f"there is already a way to count {ballot!r} ballots called {name!r}")
    COUNTERS.update({(name, ballot): rule for ballot in ballots})
