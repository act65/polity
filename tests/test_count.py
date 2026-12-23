"""Counting rules against brute-force references."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from polity import count

KEY = jax.random.PRNGKey(0)


def random_ballots(rng, n=9, D=5):
    ok = np.ones(D, bool)
    ok[rng.integers(3, D + 1):] = False
    r = np.array([rng.permutation(D) + 1 for _ in range(n)]) * ok
    r[rng.random(n) < 0.15] = 0                         # abstainers
    return r, rng.integers(1, 4, n).astype(np.float32), ok


def ref_pairs(r, w, ok):
    D = len(ok)
    return np.array([[sum(wi for ri, wi in zip(r, w) if ri[a] > ri[b]) if ok[a] and ok[b] else 0
                      for b in range(D)] for a in range(D)], float)


def test_borda_and_pairwise_match_reference():
    rng = np.random.default_rng(0)
    for _ in range(40):
        r, w, ok = random_ballots(rng)
        P = ref_pairs(r, w, ok)
        assert np.allclose(count.pairwise(jnp.array(r), jnp.array(w), jnp.array(ok)), P)
        assert np.allclose(count.borda(jnp.array(r), jnp.array(w), jnp.array(ok)), P.sum(1))


def test_irv_matches_reference():
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(80):
        r, w, ok = random_ballots(rng)
        alive, tie = [d for d in range(len(ok)) if ok[d]], False
        while len(alive) > 1:
            v = {d: 0.0 for d in alive}
            for ri, wi in zip(r, w):
                best = max(alive, key=lambda d: ri[d])
                if ri[best] > 0:
                    v[best] += wi
            low = min(v.values())
            tie |= sum(x == low for x in v.values()) > 1
            alive.remove(min(alive, key=lambda d: v[d]))
        if tie or not r.any():
            continue
        checked += 1
        got = count.irv(KEY, jnp.array(r), jnp.array(w), jnp.array(ok))
        assert int(jnp.argmax(got)) == alive[0]
    assert checked > 20


def test_schulze_elects_the_condorcet_winner_and_matches_beatpaths():
    rng = np.random.default_rng(2)
    cycles = 0
    for _ in range(80):
        r, w, ok = random_ballots(rng, n=5, D=4)
        P, D = ref_pairs(r, w, ok), len(ok)
        roads = [d for d in range(D) if ok[d]]

        def strength(a, b):      # the best over all simple paths of the weakest win along it
            best = 0.0
            mids = [x for x in roads if x not in (a, b)]
            for k in range(len(mids) + 1):
                for mid in itertools.permutations(mids, k):
                    path = [a, *mid, b]
                    links = [P[x, y] if P[x, y] > P[y, x] else 0 for x, y in zip(path, path[1:])]
                    best = max(best, min(links))
            return best
        winners = [a for a in roads if all(strength(a, b) >= strength(b, a) for b in roads if b != a)]
        got = np.array(count.schulze(jnp.array(r), jnp.array(w), jnp.array(ok)))
        assert int(np.argmax(np.where(ok, got, -1))) in winners
        condorcet = [a for a in roads if all(P[a, b] > P[b, a] for b in roads if b != a)]
        cycles += not condorcet
        if condorcet:
            assert int(np.argmax(np.where(ok, got, -1))) == condorcet[0]
    assert cycles > 0


def test_star_runoff_can_overturn_the_top_score():
    r = jnp.array([[5, 4, 0]] * 3 + [[0, 1, 0]] * 4)     # scores 15, 16; pairwise 3 v 4 -> 1
    r2 = jnp.array([[5, 0, 0]] * 2 + [[2, 3, 0]] * 3)    # scores 16, 9; pairwise 2 v 3 -> 1
    ok, w = jnp.ones(3, bool), jnp.ones
    assert int(jnp.argmax(count.star(r, w(7), ok))) == 1
    assert int(jnp.argmax(count.tally_sum(r2, w(5), ok))) == 0
    assert int(jnp.argmax(count.star(r2, w(5), ok))) == 1


def test_lottery_is_proportional():
    r = jnp.array([[1, 0]] * 3 + [[0, 1]])
    keys = jax.random.split(KEY, 4000)
    wins = jax.vmap(lambda k: jnp.argmax(count.lottery(k, r, jnp.ones(4), jnp.ones(2, bool))))(keys)
    assert float(wins.mean()) == pytest.approx(0.25, abs=0.03)


def rho(sup_have, cost):
    """The smallest maximum payment with which these supporters can raise the cost (bisection)."""
    if sup_have.sum() < cost - 1e-6:
        return np.inf
    lo, hi = 0.0, cost
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if np.minimum(sup_have, mid).sum() >= cost else (mid, hi)
    return hi


def test_equal_shares_buys_the_cheapest_per_supporter_at_every_step():
    """Replay the purchases (any order of ties is legitimate): each must have the least rho
    among what is left, and at the end nothing left may be affordable to its supporters."""
    rng, bought = np.random.default_rng(3), 0
    for _ in range(40):
        A, cost = rng.random((12, 6)) < 0.35, 5.0
        budget = float(rng.integers(5, 40))
        got = np.array(count.equal_shares(jnp.array(A), jnp.ones(12), cost, budget))
        order = list(np.argsort(-got)[:(got > 0).sum()])
        have, left = np.full(12, budget / 12), list(range(6))
        for p in order:
            r = {q: rho(have[A[:, q]], cost) for q in left}
            assert np.isfinite(r[p]) and r[p] <= min(r.values()) + 1e-4
            have[A[:, p]] -= np.minimum(have[A[:, p]], r[p])
            left.remove(p)
        assert all(have[A[:, q]].sum() < cost + 1e-3 for q in left)
        bought += len(order)
    assert bought > 20


def test_the_median_grade_ignores_how_extreme_the_extremes_are():
    r = jnp.array([[5, 3]] * 2 + [[0, 3]] * 3)           # totals 10 and 15; medians 0 and 3
    r2 = jnp.array([[5, 3]] * 2 + [[2, 3]] * 3 + [[5, 0]] * 2)     # totals 26, 15; medians 5 v 3 -> 0
    ok = jnp.ones(2, bool)
    assert int(jnp.argmax(count.median(r, jnp.ones(5), ok))) == 1
    assert int(jnp.argmax(count.median(r2, jnp.ones(7), ok))) == 0
    r3 = jnp.array([[5, 3]] * 4 + [[0, 4]] * 5)          # medians 0 v 4, whatever the fives say
    assert int(jnp.argmax(count.median(r3, jnp.ones(9), ok))) == 1
    rng = np.random.default_rng(5)
    for _ in range(40):
        g, w = rng.integers(0, 6, (9, 4)), rng.integers(1, 4, 9)
        got = np.array(count.median(jnp.array(g), jnp.array(w, jnp.float32), jnp.ones(4, bool)))
        reps = np.repeat(g, w * (g > 0).any(1), axis=0)
        low = np.sort(reps, 0)[(len(reps) - 1) // 2]     # lower median, by brute force
        assert low[got.argmax()] == low.max()
