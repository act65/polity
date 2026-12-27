"""Votes that reach further than the next step: the slate, the commitment, and both under every mechanism."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from polity import HORIZONS, NAMED, Choice, Horizon, Mechanism, Polity, Schema, agenda, horizons, plans, sincere

KEY = jax.random.PRNGKey(0)


def tastes(rng, N=9, n=3, reach=3, closed=0.2):
    """Worth of every plan, by length. Some steps can't be taken, and then nothing that begins with them can."""
    out, shut = [], np.zeros((1, 1), bool)
    for k in range(1, reach + 1):
        shut = np.repeat(shut, n, 1) | (rng.random((1, n ** k)) < closed) & (np.arange(n ** k) % n > 0)
        out.append(jnp.asarray(np.where(shut, -np.inf, rng.normal(size=(N, n ** k))), jnp.float32))
    return out


def test_plans_are_in_the_order_of_their_digits():
    assert plans(3, 2).tolist() == [list(p) for p in itertools.product(range(3), repeat=2)]


def test_what_does_not_work_says_so():
    for bad in ({"reach": 0}, {"binds": 2}, {"reach": 2, "binds": 0}, {"agenda": "chair"}, {"agenda": "fitted"}, {"notice": -1}, {"most": 1}):
        with pytest.raises(ValueError):
            Horizon(**bad)
    every = horizons(3)
    assert len(set(every)) == len(every) == 6 + 6 + 5
    with pytest.raises(ValueError):
        Horizon(reach=2).slate(KEY, [jnp.zeros((4, 3))])


# ----------------------------------------------------------------- the commitment

def follow(h, votes):
    """What is done when vote after vote returns ``votes``, and at which rounds there was one."""
    q, done, asked = h.start(), [], []
    votes = iter(votes)
    for t in range(12):
        if h.due(q):
            asked.append(t)
            q = h.settle(q, jnp.array(next(votes), jnp.int32))
        step, q = h.advance(q)
        done.append(int(step))
    return done, asked, q


def test_a_term_binds_and_a_rolling_plan_does_not():
    votes = [[10 * i, 10 * i + 1, 10 * i + 2] for i in range(1, 13)]
    assert follow(Horizon(3, 3), votes)[:2] == ([10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42], [0, 3, 6, 9])
    done, asked, q = follow(Horizon(3, 1), votes)
    assert done == [10 * i for i in range(1, 13)] and asked == list(range(12)) and q.meant.tolist() == [121, 122, -1]
    assert follow(Horizon(3, 2), votes)[0][:5] == [10, 11, 20, 21, 30]


def test_what_is_settled_is_never_taken_back():
    h = Horizon(3, 2, notice=2)
    q = h.settle(h.start(), jnp.array([1, 2, 3]))
    q = h.settle(q, jnp.array([4, 5, 6]))
    assert q.settled.tolist() == [1, 2, 4, 5, -1] and q.meant.tolist() == [6, -1, -1] and not h.due(q)
    again = h.settle(q, jnp.array([7, 8, 9]))
    assert all((a == b).all() for a, b in zip(q, again))
    _, q = h.advance(h.advance(q)[1])
    assert h.due(q) and q.settled.tolist() == [4, 5, -1, -1, -1]
    q = h.settle(q, jnp.array([-1, -1, -1]))                                     # nobody decided
    assert q.settled.tolist() == [4, 5, -1, -1, -1] and q.meant.tolist() == [-1] * 3


def test_a_plan_shorter_than_the_reach_settles_what_it_has():
    h = Horizon(3, 3)
    assert h.settle(h.start(), jnp.array([1, -1, -1])).settled.tolist() == [1, -1, -1]


# ----------------------------------------------------------------- who writes the ballot

def test_plans_put_forward_by_lot():
    rng, h, firsts = np.random.default_rng(1), Horizon(3, agenda="lot", most=4, least=3), set()
    draw = jax.jit(lambda k, v, here, meant, fill: h.slate(k, v, here, meant, fill))
    for i in range(40):
        v, here, fill = tastes(rng), jnp.array(rng.random(9) < 0.4), jnp.array(rng.random(27), jnp.float32)
        s = draw(jax.random.PRNGKey(i), v, here, jnp.full(3, -1), fill)
        at, exists = s.at[s.ok].tolist(), int(jnp.isfinite(v[2][0]).sum())
        best = {int(v[2][j].argmax()) for j in range(9) if here[j]}
        assert len(set(at)) == len(at) == max(min(len(best), 4), min(3, exists)) and jnp.isfinite(v[2][:, jnp.array(at)]).all()
        for a, who in zip(at, s.by.tolist()):
            assert (here[who] and int(v[2][who].argmax()) == a) if who >= 0 else a not in best
        added = [a for a, who in zip(at, s.by.tolist()) if who < 0]
        rest = [a for a in np.argsort(-np.asarray(fill)) if a not in best and jnp.isfinite(v[2][0, a])]
        assert added == rest[:len(added)]
        assert np.allclose(s.worth(v)[:, s.ok], v[2][:, jnp.array(at)]) and jnp.isneginf(s.worth(v)[:, ~s.ok]).all()
    v = tastes(rng, closed=0)
    for i in range(40):
        firsts.add(int(draw(jax.random.PRNGKey(i), v, jnp.ones(9, bool), jnp.full(3, -1), jnp.zeros(27)).by[0]))
    assert len(firsts) > 3                                                       # nobody has a right to go first


def test_what_was_meant_is_on_the_next_ballot():
    rng, h = np.random.default_rng(2), Horizon(3, agenda="lot")
    v, fill = tastes(rng, closed=0), jnp.array(rng.random(27), jnp.float32)
    s = h.slate(KEY, v, meant=jnp.array([2, 1, -1]), fill=fill)
    assert s.kept.tolist() == [True] + [False] * 4 and s.by[0] == -1
    assert int(s.at[0]) == 2 * 9 + 1 * 3 + int(fill[21:24].argmax())
    assert not h.slate(KEY, v, meant=jnp.full(3, -1)).kept.any()
    assert Horizon(3).slate(KEY, v, meant=jnp.array([2, 1, -1])).kept.sum() == 3


def cost_of(values, here, split, sizes, price):
    """What a ballot loses, the long way round."""
    n, prefix, named, first = values[0].shape[1], (), 0, None
    for steps, size in zip(split, sizes):
        k = len(prefix) + steps
        ways = [(p, np.asarray(values[k - 1])[here, i]) for i, p in enumerate(plans(n, k).tolist())
                if tuple(p[:len(prefix)]) == prefix and np.isfinite(values[k - 1][0, i])]
        tops = np.argmax([x for _, x in ways], 0)
        ways = [ways[i] for i in sorted(range(len(ways)), key=lambda i: (-(tops == i).sum(), -ways[i][1].sum()))][:size]
        first = first or [p for p, _ in ways]
        named += steps * len(ways)
        prefix, got = max(((tuple(p), x.sum()) for p, x in ways), key=lambda x: x[1])
    return -got + here.sum() * price * named, first


def test_the_fitted_ballot_is_the_best_there_is():
    rng, seen = np.random.default_rng(3), set()
    write = {p: jax.jit(lambda v, here, h=Horizon(3, 3, "fitted", most=4, price=p): h.slate(KEY, v, here)) for p in (0.0, 0.02, 0.2)}
    for i in range(45):
        price = (0.0, 0.02, 0.2)[i % 3]
        v, here = tastes(rng, N=7), rng.random(7) < 0.8
        here[0] = True
        s = write[price](v, jnp.array(here))
        every = [(*cost_of(v, here, split, (4,) * (len(split) - 1) + (size,), price), split) for split in ((1, 1, 1), (1, 2), (2, 1), (3,))
                 for size in (range(2, 5) if split[-1] > 1 else [4])]
        best = min(c for c, _, _ in every)
        first = next(f for c, f, _ in every if c <= best + 1e-5 * (1 + abs(best)))
        assert plans(3, int(s.length))[s.at[s.ok]].tolist() == first
        seen.add(int(s.length))
    assert seen == {1, 2, 3}


def test_a_writer_of_your_own():
    def chair(horizon, key, values, present, carries_on, fill):
        """Voter 0 puts their two favourites on the ballot."""
        at = jnp.argsort(-values[-1][0])[:horizon.size(values[0].shape[1])]
        rank = jnp.arange(len(at))
        return agenda.Slate(at.astype(jnp.int32), jnp.int32(horizon.reach), rank < 2, jnp.where(rank < 2, 0, -1), jnp.zeros(len(at), bool))
    agenda.register("chair", chair)
    try:
        v = tastes(np.random.default_rng(4), closed=0)
        s = Horizon(3, agenda="chair").slate(KEY, v)
        assert s.ok.sum() == 2 and s.worth(v)[0, 0] == v[2][0].max()
        with pytest.raises(ValueError):
            agenda.register("chair", chair)
    finally:
        del agenda.WRITERS["chair"]


# ----------------------------------------------------------------- with a mechanism

def valley(horizon, mechanism, rounds=6, N=11):
    """Two ways on: stay (worth 0), or set out (-1), which pays 5 if it is followed by going on. Returns what the average voter gets."""
    polity = Polity(Schema(N, (Choice("way", horizon.size(2)),)), mechanism)

    def plan_worth(out, k):
        p = plans(2, k)
        total = jnp.zeros(len(p))
        for j in range(k):
            total, out = total + jnp.where(p[:, j] == 1, jnp.where(out, 5.0, -1.0), 0.0), (p[:, j] == 1) & ~out
        return jnp.tile(total, (N, 1))

    def one(carry, key):
        state, queue, out = carry
        k = jax.random.split(key, 5)
        planned = queue.settled                                                  # judged from where the settled steps will have led
        away = jax.lax.fori_loop(0, len(planned), lambda i, a: jnp.where(planned[i] < 0, a, (planned[i] == 1) & ~a), out)
        values = [plan_worth(away, j) for j in range(1, horizon.reach + 1)]
        slate = horizon.slate(k[0], values, meant=queue.meant)
        ctx = polity.context(open={"way": slate.ok}, credits=jnp.full(N, 100))
        ballot = sincere(k[1], polity, state, ctx, {"way": slate.worth(values)})
        state, outcome, _ = polity.decide(k[2], state, ballot, ctx)
        queue = horizon.settle(queue, horizon.steps(slate, polity.pick(k[3], "way", outcome, ctx), 2))
        step, queue = horizon.advance(queue)
        got = jnp.where(step == 1, jnp.where(out, 5.0, -1.0), 0.0)
        return (state, queue, (step == 1) & ~out), got
    start = (polity.init(KEY), horizon.start(), jnp.array(False))
    return float(jax.jit(lambda ks: jax.lax.scan(one, start, ks)[1].sum())(jax.random.split(KEY, rounds)))


def test_only_a_vote_that_reaches_far_enough_crosses_the_valley():
    assert valley(HORIZONS["step"], Mechanism(ballot="approval")) == 0
    for h in (Horizon(2), Horizon(2, 2), Horizon(2, 2, notice=1), Horizon(2, 1, "lot"), Horizon(2, 2, "lot"), Horizon(2, 2, "fitted")):
        assert valley(h, Mechanism(ballot="approval")) == 12, h
    assert valley(HORIZONS["term"], Mechanism(ballot="approval")) == 8


def test_a_fitted_ballot_can_put_things_off_for_ever():
    """With three steps to look at, setting out tomorrow is as good as today, and of two as good it settles less at once. A trap to know about."""
    assert valley(HORIZONS["fitted"], Mechanism(ballot="approval")) == 0


@pytest.mark.parametrize("name", [n for n, m in NAMED.items() if m.voters not in ("parties", "nobody") and m.check == "none"])
def test_every_way_of_counting_can_count_plans(name):
    assert valley(Horizon(2, 2, "lot"), NAMED[name]) >= (0 if name == "conviction" else 12)
