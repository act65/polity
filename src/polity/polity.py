"""A schema run under a mechanism: ballots in, outcomes out.

    polity = Polity(schema, mechanism, settings)
    state = polity.init(key)
    each round:
        state, outcome, receipt = polity.decide(key, state, ballot, ctx)
        ...you carry out the outcome, and say what actually happened...
        state, revolt = polity.close(key, state, ballot, ctx, chosen={...}, passed={...})

A ``Polity`` is hashable and holds no arrays, so close over it or pass it to ``jax.jit`` as a
static argument; its methods are pure and can be vmapped. Its branches are settled at compile
time. It never touches your world: everything it needs to know comes in a ``Context``, and all
it says is an ``Outcome``. Support of zero everywhere means **nobody decided**, and what then
happens is up to you.

Shapes: N voters, G groups, Q parties, n options of a decision. Dicts are keyed by decision.

Details worth knowing:

* **Parties.** Platforms take a position on some of the questions. Every ``term`` rounds
  people cast a party vote and a vote for their group's own seat; the house is filled by
  Sainte-Laguë among parties over the threshold or holding a group's seat, and overhang is
  kept. Questions no party stands for are decided by nobody.
* **Senate** (and **panel**). ``panel_size`` people spread over the groups, drawn by lot each
  term. A panel decides like a jury; a senate can only say no.
* **Dictator.** One person, for life; if more than ``revolt`` of the others rise in the same
  round, a new one is drawn.
* **Liquid.** Delegations stand until withdrawn and follow chains. A delegate gets the votes
  *and* the attention of everyone behind them. Votes caught in a cycle are lost until
  somebody breaks it.
* **Conviction.** Stakes stand until moved, so attention spent once keeps working. Conviction
  is spent when a project or motion passes or a goal is reached.
* **Market.** The dearest option wins; pay the bets out with ``settle`` once you know how it
  turned out. Budgets are still voted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import count
from .mechanism import OFFICES, Mechanism, Settings
from .schema import Choice, Dial, Fund, Motion, Schema

KEEP = -2     # Ballot.delegate: leave my delegation as it is


class Ballot(NamedTuple):
    """One round's ballots, every voter at once. Each mechanism reads the fields it uses.

    ``marks`` carries every kind of ballot: signed votes; a single 1; approvals (0/1);
    grades (0..5); a ranking, written as points (higher is better, 0 is unranked); or signed
    shares in a market. Under conviction voting a positive number *sets* your standing stake
    on a question, a negative one withdraws it, and 0 leaves it standing."""
    marks: dict                # i32[N, n] per decision
    goals: dict                # i32[N, n_goals] per choice: conviction voting's stakes
    party: jnp.ndarray         # i32[N]    party vote (-1: none)
    local: jnp.ndarray         # i32[N]    vote for the group's own seat (-1: none)
    delegate: jnp.ndarray      # i32[N]    hand my vote to this voter from the next round on
                               #           (KEEP: no change, -1: take it back)
    revolt: jnp.ndarray        # bool[N]   rise against the dictator


class State(NamedTuple):
    """What the institutions remember between rounds."""
    office: jnp.ndarray        # bool[N]   who holds office: the jury, the dictator, or the senate
    delegate: jnp.ndarray      # i32[N]    standing delegation (-1: none)
    owed: jnp.ndarray          # f32[N]    weight built up by losing
    stakes: dict               # i32[N, n] per standing decision (goals, for a choice)
    conviction: dict           # f32[n]    ...and what they have built up to
    seats: jnp.ndarray         # i32[Q]    the house
    platforms: dict            # i32[Q, n] per decision (goals, for a choice): what each party stands for


class Context(NamedTuple):
    """What a mechanism needs to know about your world this round. ``Polity.context`` fills in
    whatever you leave out."""
    turn: jnp.ndarray          # i32       rounds so far
    present: jnp.ndarray       # bool[N]   absentees neither vote nor count
    credits: jnp.ndarray       # i32[N]    what each may spend on votes (you keep the accounts)
    wealth: jnp.ndarray        # f32[N]    read where weight is "coins"
    bonus: jnp.ndarray         # i32[N]    extra attention
    open: dict                 # bool[n]   choices: which options exist; funds: which projects can be bought
    pull: dict                 # f32[n, n_goals]  how far each option of a choice serves each goal
    budget: dict               # f32       what each fund has to spend


class Outcome(NamedTuple):
    """Per decision. Choices: f32[n] support, most wins, all zero if undecided. Funds: f32[n]
    net support, > 0 passes (best first), < 0 is blocked, 0 undecided. Motions: bool[n].
    Dials: f32, > 0 up, < 0 down."""
    support: dict
    struck: dict               # choices and funds: had support, but a check stopped it


class Receipt(NamedTuple):
    ballot: Ballot             # as counted: clipped to the rules, invalid ones emptied
    cost: jnp.ndarray          # i32[N]    credits to charge
    valid: jnp.ndarray         # bool[N]


def sainte_lague(votes, eligible, n_seats: int):
    """Allocate n_seats by Sainte-Laguë (divisors 1, 3, 5, ...) among eligible parties."""
    def body(_, seats):
        quot = jnp.where(eligible, votes / (2 * seats + 1), -1.0)
        win = jnp.argmax(quot)
        return seats.at[win].add((quot[win] > 0).astype(jnp.int32))
    return jax.lax.fori_loop(0, n_seats, body, jnp.zeros(votes.shape[0], jnp.int32))


@dataclass(frozen=True)
class Polity:
    schema: Schema
    mechanism: Mechanism = Mechanism()
    settings: Settings = Settings()

    def __post_init__(self):
        why = self.mechanism.problem()
        if why:
            raise ValueError(why)
        motions = {d.name for d in self.schema.of(Motion)}
        names = {d.name for d in self.schema.decisions}
        if not set(self.mechanism.by_lot) <= motions:
            raise ValueError(f"by_lot must name motions, not {set(self.mechanism.by_lot) - motions}")
        if not set(self.mechanism.closed) <= names:
            raise ValueError(f"closed names no decision: {set(self.mechanism.closed) - names}")

    # ------------------------------------------------------------- shapes and blanks

    @property
    def N(self) -> int:
        return self.schema.voters

    @property
    def groups(self):
        return jnp.array(self.schema.group_of, jnp.int32)

    def asked(self, *kinds):
        """The decisions of these kinds (all, if none are given) that are put to the vote."""
        return tuple(d for d in self.schema.decisions
                     if d.name not in self.mechanism.closed and (not kinds or isinstance(d, kinds)))

    @property
    def standing(self):
        return tuple(d for d in self.schema.standing if d.name not in self.mechanism.closed)

    def blank(self) -> Ballot:
        """A ballot on which nobody says anything."""
        N = self.N
        return Ballot(marks={d.name: jnp.zeros((N, d.n), jnp.int32) for d in self.schema.decisions},
                      goals={d.name: jnp.zeros((N, d.n_goals), jnp.int32) for d in self.schema.of(Choice)},
                      party=jnp.full(N, -1, jnp.int32), local=jnp.full(N, -1, jnp.int32),
                      delegate=jnp.full(N, KEEP, jnp.int32), revolt=jnp.zeros(N, bool))

    def context(self, turn=0, present=None, credits=None, wealth=None, bonus=None, open=None, pull=None,
                budget=None) -> Context:
        """A ``Context``, with harmless defaults: everyone is here, every option is open,
        money is no object, and there are no credits."""
        N = self.N
        both = self.schema.of(Choice) + self.schema.of(Fund)
        return Context(
            turn=jnp.asarray(turn, jnp.int32),
            present=jnp.ones(N, bool) if present is None else present,
            credits=jnp.zeros(N, jnp.int32) if credits is None else credits,
            wealth=jnp.zeros(N) if wealth is None else wealth,
            bonus=jnp.zeros(N, jnp.int32) if bonus is None else bonus,
            open={d.name: jnp.ones(d.n, bool) for d in both} | (open or {}),
            pull={d.name: jnp.eye(d.n, d.n_goals) for d in self.schema.of(Choice)} | (pull or {}),
            budget={d.name: jnp.float32(1e9) for d in self.schema.of(Fund)} | (budget or {}))

    def init(self, key, present=None, platforms=None) -> State:
        """Institutions before the first round. Parties get ``random_platforms`` unless you
        bring your own."""
        k_office, k_plat = jax.random.split(key)
        N = self.N
        size = lambda d: d.n_goals if isinstance(d, Choice) else d.n            # noqa: E731
        return State(
            office=self.new_office(k_office, jnp.ones(N, bool) if present is None else present),
            delegate=jnp.full(N, -1, jnp.int32), owed=jnp.ones(N),
            stakes={d.name: jnp.zeros((N, size(d)), jnp.int32) for d in self.schema.standing},
            conviction={d.name: jnp.zeros(size(d)) for d in self.schema.standing},
            seats=jnp.zeros(self.settings.parties, jnp.int32),
            platforms=self.random_platforms(k_plat) if platforms is None else platforms)

    def random_platforms(self, key, breadth: int = 6, among=None) -> dict:
        """Every party takes a position on ``breadth`` questions at random, and a side on each
        dial. ``among`` {name: indices or None for all} narrows what platforms may cover."""
        Q = self.settings.parties
        size = lambda d: d.n_goals if isinstance(d, Choice) else d.n            # noqa: E731
        plat = {d.name: jnp.zeros((Q, size(d)), jnp.int32) for d in self.schema.decisions}
        among = {d.name: None for d in self.schema.decisions if not isinstance(d, Dial)} if among is None else among
        cover = [(name, jnp.arange(plat[name].shape[1]) if idx is None else jnp.asarray(idx))
                 for name, idx in among.items()]
        U = sum(len(idx) for _, idx in cover)
        k = min(breadth, U)
        picks = jax.vmap(lambda kk: jax.random.choice(kk, U, (k,), replace=False))(jax.random.split(key, Q))
        on = jnp.zeros((Q, U), jnp.int32).at[jnp.arange(Q)[:, None], picks].set(1)
        at = 0
        for name, idx in cover:
            plat[name] = plat[name].at[:, idx].set(on[:, at:at + len(idx)])
            at += len(idx)
        for i, d in enumerate(self.schema.of(Dial)):
            plat[d.name] = jax.random.randint(jax.random.fold_in(key, i), (Q, 1), -1, 2)
        return plat

    # ------------------------------------------------------------- who, and with what weight

    def roots(self, state: State):
        """(root, valid): follow every delegation to its end; invalid if it ends in a cycle."""
        me = jnp.arange(self.N, dtype=jnp.int32)
        to = jnp.where(state.delegate >= 0, state.delegate, me)
        for _ in range(max(1, self.N.bit_length())):
            to = to[to]
        return to, state.delegate[to] < 0

    def weights(self, state: State, ctx: Context):
        """f32[N] the weight of each ballot this round (0: no vote)."""
        m = self.mechanism
        w = state.office.astype(jnp.float32) if m.voters in OFFICES or m.senate else jnp.ones(self.N)
        w = w * ctx.present
        if m.weight == "coins":
            w = w * (1.0 + jnp.maximum(ctx.wealth, 0.0))
        if m.weight == "liquid":
            root, valid = self.roots(state)
            w = jax.ops.segment_sum(w * valid, root, num_segments=self.N)
        return w

    def attention(self, state: State, ctx: Context):
        """i32[N] how many questions each voter may take up this round."""
        m, st = self.mechanism, self.settings
        if not m.direct:
            a = jnp.where(state.office, st.office_attention, 0) if m.senate else jnp.zeros(self.N, jnp.int32)
        elif m.voters in OFFICES:
            a = jnp.where(state.office, st.office_attention + ctx.bonus, 0)
        else:
            a = st.attention + ctx.bonus
            if m.weight == "liquid":
                root, valid = self.roots(state)
                pooled = jax.ops.segment_sum(a * valid * ctx.present, root, num_segments=self.N)
                a = jnp.minimum(pooled, st.office_attention + ctx.bonus)
        return a * ctx.present

    def can_revolt(self, state: State, ctx: Context):
        """Who may rise up: everyone but the dictator."""
        return ~state.office & ctx.present if self.mechanism.voters == "dictator" else jnp.zeros(self.N, bool)

    # ------------------------------------------------------------- reading a ballot

    def sanitise(self, ballot: Ballot, state: State, ctx: Context) -> Ballot:
        """Clip a ballot to what the rules allow (before costing it); absentees say nothing."""
        m, st = self.mechanism, self.settings
        row, marks, goals = ctx.present[:, None], {}, {}
        for d in self.schema.decisions:
            x = ballot.marks[d.name] * ctx.open[d.name] if isinstance(d, Choice) else ballot.marks[d.name]
            if isinstance(d, Choice):
                g = ballot.goals[d.name]
                x, g = (jnp.zeros_like(x), g) if m.budget == "conviction" else (x, jnp.zeros_like(g))
                goals[d.name] = g * row * (d.name not in m.closed)
                x = self._clip_choice(x)
                if m.senate:                             # senators can only say no
                    x = jnp.clip(ballot.marks[d.name] * ctx.open[d.name], -1, 0)
            elif isinstance(d, Fund):
                if m.budget != "conviction" and not m.priced:
                    x = jnp.clip(x, -1, 1)
                if m.senate:
                    x = jnp.minimum(x, 0)
            elif isinstance(d, Motion):
                if d.needs == "majority":
                    x = jnp.clip(x, 0, 1)
                elif m.budget != "conviction":
                    x = jnp.maximum(x, 0) if m.priced else jnp.clip(x, 0, 1)
                x = x * (not m.senate)
            else:
                x = (x if m.priced else jnp.clip(x, -1, 1)) * m.direct
            marks[d.name] = x * row * (d.name not in m.closed)
        here = ctx.present
        return Ballot(marks, goals, party=jnp.where(here, ballot.party, -1), local=jnp.where(here, ballot.local, -1),
                      delegate=jnp.where(here, ballot.delegate, KEEP),
                      revolt=ballot.revolt & self.can_revolt(state, ctx))

    def _clip_choice(self, x):
        kind, n = self.mechanism.ballot, x.shape[1]
        if kind == "single":
            return jax.nn.one_hot(jnp.argmax(x, axis=1), n, dtype=jnp.int32) * (x.max(1) > 0)[:, None]
        if kind == "signed" and self.mechanism.priced or kind == "standing":
            return x
        most = self.settings.max_shares
        return jnp.clip(x, *{"approval": (0, 1), "score": (0, 5), "ranked": (0, n), "market": (-most, most),
                             "signed": (-1, 1)}[kind])

    def cost(self, state: State, ballot: Ballot, ctx: Context):
        """(credits, attention used, valid) per voter. A choice takes up one question however
        many options you mark; votes for parties, delegating and rising up are free."""
        m = self.mechanism
        used = cost = jnp.zeros(self.N, jnp.int32)
        for d in self.schema.decisions:
            x = ballot.marks[d.name]
            if isinstance(d, Choice):
                used = used + (x != 0).any(1) + (ballot.goals[d.name] != 0).sum(1)
                if m.ballot != "signed":
                    continue                             # only for-and-against votes have a price
            else:
                used = used + (x != 0).sum(1)
            if m.priced:
                cost = cost + m.price(x).sum(1)
        valid = (used <= self.attention(state, ctx)) & (cost <= ctx.credits)
        if m.budget == "conviction":
            staked = sum(x.sum(1) for x in self.new_stakes(state, ballot).values())
            valid = valid & (staked <= self.settings.stake_tokens)
        return cost, used, valid

    @staticmethod
    def void(ballot: Ballot, valid) -> Ballot:
        """Empty the marks of invalid ballots."""
        keep = lambda x: x * valid[:, None]                                      # noqa: E731
        return ballot._replace(marks=jax.tree_util.tree_map(keep, ballot.marks),
                               goals=jax.tree_util.tree_map(keep, ballot.goals), revolt=ballot.revolt & valid)

    # ------------------------------------------------------------- elections and offices

    def is_election(self, ctx: Context):
        return (self.mechanism.voters == "parties") & (ctx.turn % self.settings.term == 0)

    def elect(self, key, ballot: Ballot):
        """i32[Q] seats per party, from party votes and each group's vote for its own seat."""
        Q, st = self.settings.parties, self.settings
        votes = jax.nn.one_hot(ballot.party, Q, dtype=jnp.float32).sum(0)              # -1 -> zeros
        local = jax.nn.one_hot(ballot.local, Q, dtype=jnp.float32)
        by_group = jax.ops.segment_sum(local, self.groups, num_segments=self.schema.n_groups)   # [G, Q]
        noise = jax.random.uniform(key, by_group.shape, maxval=0.1)                    # breaks ties
        winner = jnp.where(by_group.sum(1) > 0, jnp.argmax(by_group + noise, axis=1), -1)
        own = jax.nn.one_hot(winner, Q, dtype=jnp.int32).sum(0)
        share = votes / jnp.maximum(votes.sum(), 1.0)
        eligible = (share >= st.threshold) | (own > 0)
        return jnp.maximum(sainte_lague(votes, eligible & (votes > 0), st.house), own)  # overhang kept

    def new_office(self, key, present):
        """bool[N] a jury by lot, one dictator, or a panel or senate spread over the groups.
        Drawn from those present; if there are too few, some offices stay empty."""
        N, m, st = self.N, self.mechanism, self.settings
        if m.senate or m.voters == "panel":
            G, g = self.schema.n_groups, self.groups
            # the k-th member of every group's random order; groups take turns until the panel is full
            lot = jax.random.uniform(key, (N,)) + ~present
            order = ((g[None, :] == g[:, None]) & (lot[None, :] < lot[:, None])).sum(1)
            pick = jnp.argsort(order * G + g + ~present * N * G)[:st.panel_size]
        else:
            drawn = jax.random.choice(key, N, (N,), replace=False)
            size = 1 if m.voters == "dictator" else min(st.jury_size, N)
            pick = drawn[jnp.argsort(~present[drawn], stable=True)][:size]
        return jnp.zeros(N, bool).at[pick].set(True) & present

    # ------------------------------------------------------------- conviction

    def new_stakes(self, state: State, ballot: Ballot) -> dict:
        """Standing stakes after this ballot: positive sets, negative withdraws, 0 leaves alone."""
        out = {}
        for d in self.schema.standing:
            x = (ballot.goals if isinstance(d, Choice) else ballot.marks)[d.name]
            out[d.name] = jnp.where(x == 0, state.stakes[d.name], jnp.maximum(x, 0))
        return out

    @property
    def decay(self) -> float:
        return 0.5 ** (1 / self.settings.half_life)

    def conviction_needed(self, d, ctx: Context):
        """Conviction at which a question passes. Projects get dearer as they ask for a bigger
        share of what is left in the budget; motions cost nothing."""
        st = self.settings
        full = st.cv_weight * self.N * st.stake_tokens / (1 - self.decay)
        if isinstance(d, Motion):
            return full / st.cv_max_ratio ** 2
        room = st.cv_max_ratio - d.cost / jnp.maximum(ctx.budget[d.name], 1e-6)
        return jnp.where(room > 0, full / jnp.maximum(room, 1e-3) ** 2, jnp.inf)

    def convene(self, key, state: State, ballot: Ballot, ctx: Context) -> State:
        """What happens as the ballots come in: elections, and new standing stakes."""
        if self.mechanism.budget == "conviction":
            ok, new = self.cost(state, ballot, ctx)[2], self.new_stakes(state, ballot)
            stakes = {k: jnp.where(ok[:, None], x, state.stakes[k]) for k, x in new.items()}
            return state._replace(stakes=stakes, conviction={k: self.decay * state.conviction[k] + x.sum(0)
                                                             for k, x in stakes.items()})
        if self.mechanism.voters != "parties":
            return state
        return state._replace(seats=jnp.where(self.is_election(ctx), self.elect(key, ballot), state.seats))

    # ------------------------------------------------------------- the count

    def tally(self, key, state: State, ballot: Ballot, ctx: Context) -> Outcome:
        """Count (already validated) ballots, then apply the check."""
        m, support = self.mechanism, {}
        for d in self.schema.decisions:
            if m.voters == "nobody" or d.name in m.closed:
                x = {Motion: jnp.zeros(d.n, bool), Dial: jnp.float32(0)}.get(type(d), jnp.zeros(d.n))
            elif m.voters == "parties":
                x = self._house(d, state, ctx)
            else:
                x = self._direct(key, d, state, ballot, ctx)
            support[d.name] = x
        out = self._checked(support, state, ballot, ctx)
        for i, name in enumerate(m.by_lot):
            n = self.schema[name].n
            drawn = jnp.arange(n) == jax.random.randint(jax.random.fold_in(key, 7 + 1000 * i), (), 0, n)
            out.support[name] = out.support[name] | drawn
        return out

    def _house(self, d, state: State, ctx: Context):
        seats = state.seats.astype(jnp.float32)
        x = seats @ state.platforms[d.name]
        if isinstance(d, Choice):
            return jnp.where(ctx.open[d.name], ctx.pull[d.name] @ x, 0.0)
        if isinstance(d, Motion):
            return x > (seats.sum() / 2 if d.needs == "majority" else 0)
        return x[0] if isinstance(d, Dial) else x

    def _direct(self, key, d, state: State, ballot: Ballot, ctx: Context):
        m, x, wt = self.mechanism, ballot.marks[d.name], self.weights(state, ctx)
        may = self.attention(state, ctx) > 0
        standing = m.budget == "conviction"
        if isinstance(d, Dial):
            return wt @ x[:, 0].astype(jnp.float32)
        if isinstance(d, Motion) and d.needs == "majority":
            return (x * (may * wt)[:, None]).sum(0) > (may * wt).sum() / 2
        if isinstance(d, Choice):
            ok = ctx.open[d.name]
            if standing:
                return jnp.where(ok, ctx.pull[d.name] @ state.conviction[d.name], 0.0)
            return self._count(self._key(key, d), x, wt, state, ok)
        if standing:
            y, need = state.conviction[d.name], self.conviction_needed(d, ctx)
            return y >= need if isinstance(d, Motion) else jnp.where(y >= need, y, 0.0)
        if isinstance(d, Fund) and m.budget == "equal_shares":
            return count.equal_shares((x > 0) & ctx.open[d.name][None, :], may.astype(jnp.float32), d.cost,
                                      jnp.maximum(ctx.budget[d.name], 0.0))
        total = wt @ x.astype(jnp.float32)
        return total > 0 if isinstance(d, Motion) else total

    def _key(self, key, d):
        """Choices must not share their dice."""
        i = self.schema.of(Choice).index(d)
        return jax.random.fold_in(key, 100 + i) if i else key

    def _count(self, key, r, wt, state: State, ok):
        m = self.mechanism
        if m.weight == "owed":
            wt = wt * jnp.maximum(state.owed, 0.0)
        if m.ballot == "market":
            return self.prices(r) * ok * (r != 0).any()
        if m.count == "runoff":
            return count.irv(key, r, wt, ok) if m.ballot == "ranked" else count.star(r, wt, ok)
        if m.count == "lottery":
            return count.lottery(key, r, wt, ok)
        total = count.borda if m.ballot == "ranked" else count.tally_sum
        return {"pairwise": count.schulze, "median": count.median}.get(m.count, total)(r, wt, ok)

    def _checked(self, support: dict, state: State, ballot: Ballot, ctx: Context) -> Outcome:
        """Failing a quorum or a double majority leaves a question undecided; an objection or a
        senate's strike blocks it. Motions that need a majority have passed test enough; those
        that pass on any support can only fail a quorum."""
        check, wt = self.mechanism.check, self.weights(state, ctx)
        G = self.schema.n_groups
        by_group = lambda x: jax.ops.segment_sum(wt[:, None] * x, self.groups, num_segments=G)   # noqa: E731
        out, struck = {}, {}
        for d in self.schema.decisions:
            x, v = support[d.name], ballot.marks[d.name]
            had = (x != 0).any() if isinstance(d, Choice) else x > 0
            if check == "quorum" and not (isinstance(d, Motion) and d.needs == "majority"):
                touched = (v != 0).any(1, keepdims=True) if isinstance(d, Choice) else v != 0
                enough = wt @ touched.astype(jnp.float32) >= self.settings.quorum * wt.sum()
                x = x & enough if isinstance(d, Motion) else x * (enough[0] if isinstance(d, Dial) else enough)
            elif check == "groups" and isinstance(d, Fund):
                x = x * ((by_group(v) > 0).sum(0) > G / 2)
            elif check == "groups" and isinstance(d, Dial):
                x = x * ((by_group(v)[:, 0] * x > 0).sum() > G / 2)
            elif check == "groups" and isinstance(d, Choice) and d.n > 1:
                first, second = jax.lax.top_k(jnp.where(ctx.open[d.name], x, -jnp.inf), 2)[1]
                lead = by_group(v)[:, first] - by_group(v)[:, second]
                x = x * ((lead > 0).sum() >= (lead < 0).sum())
            elif check == "consensus" and not isinstance(d, Motion):
                no = ((v < 0) & (wt > 0)[:, None]).any(0)
                if isinstance(d, Dial):                                      # agreed, or left alone
                    x = x * ~(((v > 0) & (wt > 0)[:, None]).any() & no.any())
                else:
                    x = jnp.where(no, 0.0 if isinstance(d, Choice) else -1.0, x)
            elif check == "senate" and isinstance(d, (Fund, Choice)):
                cut = wt @ (v < 0).astype(jnp.float32) > wt.sum() / 2
                if isinstance(d, Fund):
                    x = jnp.where(cut, -1.0, x)
                else:
                    left = (jnp.where(cut, 0.0, x) > 0).any()                # nothing left with support: undecided
                    x = jnp.where(cut.any(), jnp.where(left, jnp.where(cut, x.min() - 1.0, x), 0.0), x)
            out[d.name] = x
            if isinstance(d, Choice):
                struck[d.name] = had & (x == 0).all()
            elif isinstance(d, Fund):
                struck[d.name] = had & (x <= 0)
        return Outcome(out, struck)

    # ------------------------------------------------------------- a whole round

    def decide(self, key, state: State, ballot: Ballot, ctx: Context):
        """(state, Outcome, Receipt) for one round of raw ballots."""
        k_convene, k_tally = jax.random.split(key)
        ballot = self.sanitise(ballot, state, ctx)
        cost, _, valid = self.cost(state, ballot, ctx)
        state = self.convene(k_convene, state, ballot, ctx)
        ballot = self.void(ballot, valid)
        return state, self.tally(k_tally, state, ballot, ctx), Receipt(ballot, cost * valid, valid)

    def pick(self, key, name: str, outcome: Outcome, ctx: Context):
        """i32 the winning option of a choice (ties by lot), or -1 if nobody decided."""
        x = outcome.support[name]
        noise = jax.random.uniform(key, x.shape, maxval=1e-3)
        win = jnp.argmax(jnp.where(ctx.open[name], x + noise, -jnp.inf))
        return jnp.where((x != 0).any(), win, -1)

    def close(self, key, state: State, ballot: Ballot, ctx: Context, chosen=None, passed=None, reached=None):
        """(state, was there a revolt?) after you have acted. ``ballot`` is the receipt's, and
        ``ctx.turn`` has moved on by one.

        chosen   {choice: i32}      the option its voters got (-1: they decided nothing)
        passed   {fund or motion: bool[n]}  what was really carried out
        reached  {choice: bool[n_goals]}    goals met (by default, the option chosen)"""
        chosen, passed, reached = chosen or {}, passed or {}, reached or {}
        m = self.mechanism
        if m.budget == "conviction":          # what has passed starts again from nothing (its stakes stay put)
            done = dict(passed)
            for d in self.schema.of(Choice):
                if d.name in reached:
                    done[d.name] = reached[d.name]
                elif d.name in chosen and not d.goals:
                    done[d.name] = jnp.arange(d.n) == chosen[d.name]
            state = state._replace(conviction={k: jnp.where(done[k], 0.0, y) if k in done else y
                                               for k, y in state.conviction.items()})
        if m.weight == "owed":
            for name, i in chosen.items():
                state = self._remember(state, ballot.marks[name][:, i] > 0, i >= 0, ctx)
        return self._recess(key, state, ballot, ctx)

    def _remember(self, state: State, glad, decided, ctx: Context) -> State:
        """Perpetual Consensus (Lackner 2020): every round everyone present is owed one more;
        those who got an option they voted for split the bill. The debt is next round's weight."""
        glad = glad & (state.owed > 0) & (self.weights(state, ctx) > 0)
        bill = glad * ctx.present.sum() / jnp.maximum(glad.sum(), 1)
        return state._replace(owed=jnp.where(decided, state.owed + ctx.present - bill, state.owed))

    def _recess(self, key, state: State, ballot: Ballot, ctx: Context):
        m, st, never = self.mechanism, self.settings, jnp.bool_(False)
        if m.voters == "dictator":
            k_new, _ = jax.random.split(key)
            rising = (ballot.revolt & self.can_revolt(state, ctx)).sum()
            revolt = rising > st.revolt * (ctx.present.sum() - 1)
            heirs = jnp.where(state.office | ~ctx.present, -jnp.inf, jax.random.uniform(k_new, (self.N,)))
            heir = jnp.arange(self.N) == jnp.argmax(heirs)
            return state._replace(office=jnp.where(revolt, heir, state.office)), revolt
        if m.voters in ("jury", "panel") or m.senate:
            redraw = ctx.turn % st.term == 0
            return state._replace(office=jnp.where(redraw, self.new_office(key, ctx.present), state.office)), never
        if m.weight == "liquid":
            me = jnp.arange(self.N)
            d = jnp.where((ballot.delegate == me) | (ballot.delegate >= self.N), -1, ballot.delegate)
            return state._replace(delegate=jnp.where(d <= KEEP, state.delegate, d).astype(jnp.int32)), never
        return state, never

    # ------------------------------------------------------------- the market

    def prices(self, shares):
        """f32[n] closing price of each option's claim, from everyone's shares i32[N, n]: the
        market's forecast of your metric, 0..1."""
        st = self.settings
        return count.market_price(shares.sum(0).astype(jnp.float32), st.market_prior, st.market_depth)

    def settle(self, shares, option, metric):
        """f32[N] winnings, once ``option`` was taken and scored ``metric`` (0..1). Every trade in a
        round clears at the closing price, so the market maker loses at most what an LMSR would;
        bets on other options are called off."""
        return shares[:, option].astype(jnp.float32) * (metric - self.prices(shares)[option])
