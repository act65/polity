"""Simulated voters. You say what every option is worth to every voter; ``sincere`` fills in
the ballot the mechanism asks for. The voters are myopic and honest: they take up the
questions that matter most to them, and say what they think.

* Where votes are priced, a motion or a dial gets one vote; the rest of what they are
  willing to spend goes in proportion to value (the optimal quadratic ballot for linear
  values), or, where n votes cost n, all on whatever matters most.
* They grade, rank or approve options by value; in a market they buy the options they like
  the look of, taking their own values as a clue to everyone's.
* Under conviction voting they spread tokens over the most valuable questions and withdraw
  them once a question no longer matters. Under parties they vote for the platform worth
  most to them. Senators strike the projects that cost them most and the worst options.
* They only say no where a "no" can block (consensus, a senate).

Delegating and rising against a dictator depend on your world, so they are left to you.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .polity import Ballot, Context, Polity, State
from .schema import Choice, Dial, Fund, Motion


@dataclass(frozen=True)
class Style:
    """How voters behave, in the units of the values you give."""
    spend: float = 0.5        # fraction of their credits they will spend in a round
    threshold: float = 0.2    # questions worth less than this are ignored
    object: float = 0.1       # a loss worth spending a "no" on
    against: float = 5.0      # signed ballots: options this much worse than average get a no
    strike: float = 2.0       # ...and for a senator
    stake: int = 3            # conviction voting: tokens put on a question at a time
    bet: float = 2.0          # market: value per share bought


def _ranks(x):
    """0 for the biggest in each row, 1 for the next, ..."""
    return jnp.argsort(jnp.argsort(-x, axis=1), axis=1)


def _mean(v, ok):
    return jnp.where(ok, v, 0).sum(1, keepdims=True) / jnp.maximum(ok.sum(1, keepdims=True), 1)


def choice_marks(value, chosen, polity: Polity, style: Style = Style()):
    """i32[N, n] a sincere ballot on one choice, of the mechanism's kind, from each voter's value
    per option (-inf: not open). Priced for-and-against votes share a budget with the other
    questions, so ``sincere`` works those out itself."""
    ok, n = jnp.isfinite(value), value.shape[1]
    v, mean, kind = jnp.where(ok, value, -1e9), _mean(value, ok), polity.mechanism.ballot
    if kind == "approval":
        b = ok & (value >= mean)
    elif kind == "score":
        lo, hi = jnp.where(ok, value, 1e9).min(1, keepdims=True), v.max(1, keepdims=True)
        b = jnp.where(ok, jnp.round(5 * (v - lo) / jnp.maximum(hi - lo, 1e-6)), 0)
    elif kind == "ranked":
        b = jnp.where(ok, n - _ranks(v), 0)
    elif kind == "market":
        most = polity.settings.max_shares
        b = jnp.where(ok, jnp.clip(jnp.round((v - mean) / style.bet), -most, most), 0)
    elif kind == "signed":         # for the best; against anything much worse than average
        b = (jax.nn.one_hot(jnp.argmax(v, 1), n, dtype=jnp.int32)
             - (jnp.where(ok, value - mean, 0.0) < -style.against)) * ok
    else:
        b = jax.nn.one_hot(jnp.argmax(v, axis=1), n)
    return b.astype(jnp.int32) * chosen[:, None]


def sincere(key, polity: Polity, state: State, ctx: Context, values: dict, net: dict | None = None,
            goals: dict | None = None, style: Style = Style()) -> Ballot:
    """Everyone's ballot.

    values  {decision: f32[N, n]}  what each option, project or motion is worth to each voter
                                   (a dial: what one step up is worth). -inf: not open
    net     {fund: f32[N, n]}      the same after paying for it, for those who can say no
                                   (by default, the values)
    goals   {choice: f32[N, n_goals]}  what each goal is worth (by default, the values)"""
    m, b = polity.mechanism, polity.blank()
    if m.voters == "nobody":
        return b
    values = {k: v[:, None] if v.ndim == 1 else v for k, v in values.items()}
    net = {d.name: values[d.name] for d in polity.schema.of(Fund)} | (net or {})
    goals = {d.name: jnp.where(jnp.isfinite(values[d.name]), values[d.name], 0.0)
             for d in polity.schema.of(Choice) if not d.goals} | (goals or {})
    if m.voters == "parties":
        return _for_parties(key, polity, state, ctx, values, net, goals, style, b)
    if m.budget == "conviction":
        return _stakes(polity, state, ctx, values, goals, style, b)
    return _marks(polity, state, ctx, values, net, style, b)


def _for_parties(key, polity, state, ctx, values, net, goals, style, b: Ballot) -> Ballot:
    u, rest = 0.0, [d for d in polity.asked() if d not in polity.standing]
    for d in polity.standing:
        u = u + (goals if isinstance(d, Choice) else values)[d.name] @ state.platforms[d.name].T
    for d in rest:
        v = values[d.name]
        u = u + (v if isinstance(d, Dial) else jnp.maximum(v, 0)) @ state.platforms[d.name].T
    u = u + 1e-3 * jax.random.normal(key, u.shape)           # indifferent voters spread out
    party = jnp.argmax(u, axis=1).astype(jnp.int32)
    b = b._replace(party=party, local=party)
    if polity.mechanism.senate:
        funds, choices, marks = polity.asked(Fund), polity.asked(Choice), dict(b.marks)
        me = state.office[:, None]
        if funds:
            bills = jnp.concatenate([(state.seats @ state.platforms[d.name]) > 0 for d in funds])
            harm = jnp.where(bills[None, :] & me, -jnp.concatenate([net[d.name] for d in funds], 1), 0.0)
            strike = (harm > style.object) & (_ranks(harm) < polity.settings.office_attention - len(choices))
            marks |= _split(-strike.astype(jnp.int32), funds)
        for d in choices:
            v = values[d.name]
            ok = jnp.isfinite(v)
            marks[d.name] = -(ok & (v < _mean(v, ok) - style.strike) & me).astype(jnp.int32)
        b = b._replace(marks=marks)
    return b


def _stakes(polity, state, ctx, values, goals, style, b: Ballot) -> Ballot:
    ds = polity.standing
    marks, goal_marks, busy = dict(b.marks), dict(b.goals), jnp.zeros(polity.N, jnp.int32)
    K = polity.attention(state, ctx)
    if ds:
        # a goal may be several rounds away, so it is worth half
        u = jnp.concatenate([goals[d.name] * 0.5 if isinstance(d, Choice) else values[d.name] for d in ds], axis=1)
        stakes = jnp.concatenate([state.stakes[d.name] for d in ds], axis=1)
        held = stakes > 0
        drop = held & (u <= style.threshold)
        fresh = jnp.where(~held & (u > style.threshold), u, 0.0)
        n_drop = jnp.minimum(drop.sum(1), K)
        free = polity.settings.stake_tokens - stakes.sum(1)     # tokens freed now are used next round
        n_new = jnp.minimum(K - n_drop, free // style.stake)
        pick = lambda x, n: (_ranks(x) < n[:, None]) & (x > 0)                   # noqa: E731
        x = style.stake * pick(fresh, n_new).astype(jnp.int32) - pick(drop.astype(jnp.float32), n_drop)
        busy = (jnp.abs(x) > 0).sum(1)
        for name, y in _split(x, ds, goals=True).items():
            (goal_marks if isinstance(polity.schema[name], Choice) else marks)[name] = y
    for i, d in enumerate(polity.asked(Dial)):
        marks[d.name] = _turn(values[d.name], (busy + i < K)[:, None], style)
    return b._replace(marks=marks, goals=goal_marks)


def _marks(polity, state, ctx, values, net, style, b: Ballot) -> Ballot:
    """Choose which questions to take up, then what to say (and spend) on each."""
    m, ds = polity.mechanism, polity.asked()
    if not ds:
        return b
    centred, worth = {}, []
    for d in ds:
        v = values[d.name]
        if isinstance(d, Choice):
            ok = jnp.isfinite(v)
            centred[d.name] = c = jnp.where(ok, v - _mean(v, ok), 0.0)
            if m.ballot == "single" and d.n > 1:
                top = jax.lax.top_k(jnp.where(ok, v, -1e9), 2)[0]
                v = jnp.where(top[:, 1] > -1e8, top[:, 0] - top[:, 1], 0.0)[:, None]
            else:
                v = jnp.sqrt((c ** 2).sum(1))[:, None]
        elif isinstance(d, Dial):
            v = jnp.abs(v)
        elif isinstance(d, Fund) and m.check == "consensus":
            v = jnp.abs(net[d.name]) * (jnp.abs(net[d.name]) > style.object)
        worth.append(v)
    worth = jnp.concatenate(worth, axis=1)
    chosen = (_ranks(worth) < polity.attention(state, ctx)[:, None]) & (worth > style.threshold)
    chosen = _split(chosen, ds, choices_are_one=True)

    marks = dict(b.marks)
    if not m.priced:
        for d in ds:
            c = chosen[d.name]
            if isinstance(d, Choice):
                marks[d.name] = choice_marks(values[d.name], c[:, 0], polity, style)
            elif isinstance(d, Dial):
                marks[d.name] = _turn(values[d.name], c, style)
            elif isinstance(d, Fund) and m.check == "consensus":
                marks[d.name] = c.astype(jnp.int32) * jnp.sign(net[d.name]).astype(jnp.int32)
            else:
                marks[d.name] = c.astype(jnp.int32)
        return b._replace(marks=marks)

    budget = jnp.floor(style.spend * ctx.credits).astype(jnp.float32)
    ones = [d for d in ds if isinstance(d, (Motion, Dial))]                      # one vote each is enough
    flat = sum((chosen[d.name].sum(1) for d in ones), jnp.zeros(polity.N, jnp.int32))
    flat_ok = budget >= flat
    for d in ones:
        c = chosen[d.name] & flat_ok[:, None]
        marks[d.name] = _turn(values[d.name], c, style) if isinstance(d, Dial) else c.astype(jnp.int32)
    rest = jnp.maximum(budget - flat * flat_ok, 0.0)
    signed = m.ballot == "signed"
    shared = polity.asked(Fund) + (polity.asked(Choice) if signed else ())       # what the rest is spread over
    if shared:
        pull = jnp.concatenate([(centred if isinstance(d, Choice) else values)[d.name] * chosen[d.name]
                                for d in shared], axis=1)
        if m.cost == "linear":       # nothing gained by spreading out: all of it on what matters most
            size = jnp.where(jnp.array([isinstance(d, Choice) for d in shared for _ in range(d.n)]),
                             jnp.abs(pull), pull)
            pile = rest.astype(jnp.int32)[:, None] * (size.max(1, keepdims=True) > 0)
            x = pile * jax.nn.one_hot(jnp.argmax(size, 1), pull.shape[1], dtype=jnp.int32) \
                * jnp.sign(pull).astype(jnp.int32)
        else:
            scale = jnp.sqrt(rest / jnp.maximum((pull ** 2).sum(1), 1e-9))
            x = jnp.trunc(scale[:, None] * pull).astype(jnp.int32)
        marks |= _split(x, shared)
    if not signed:
        for d in polity.asked(Choice):
            marks[d.name] = choice_marks(values[d.name], chosen[d.name][:, 0], polity, style)
    if m.check == "consensus":       # a "no" is worth one vote, and one is enough
        funds = polity.asked(Fund)
        for d in funds:
            no = chosen[d.name] & (net[d.name] < 0) & (budget >= 1)[:, None]
            marks[d.name] = jnp.where(no, -1, marks[d.name])
        over = sum(m.price(marks[d.name]).sum(1) for d in shared) + flat > ctx.credits
        for d in funds:
            marks[d.name] = jnp.where(over[:, None], jnp.maximum(marks[d.name], 0), marks[d.name])
    return b._replace(marks=marks)


def _turn(value, asked, style):
    """One vote up or down from those who took up the question and care about it."""
    return jnp.sign(value).astype(jnp.int32) * (asked & (jnp.abs(value) > style.threshold))


def _split(x, ds, goals=False, choices_are_one=False):
    """{decision: its columns of x}, undoing a concatenation over ``ds``."""
    out, at = {}, 0
    for d in ds:
        n = 1 if choices_are_one and isinstance(d, Choice) else d.n_goals if goals and isinstance(d, Choice) else d.n
        out[d.name] = x[:, at:at + n]
        at += n
    return out
