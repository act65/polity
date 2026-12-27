"""How decisions are made. A ``Mechanism`` answers a few questions, and every named system
(``NAMED``) is a particular set of answers. Quadratic voting, for instance, is *everyone* +
*one person, one weight* + *n votes cost n²* + *for or against each option* + *most votes wins*.

* ``voters``: who decides?
    all | jury (drawn by lot each term) | panel (the same, spread over the groups) |
    dictator (one person, until a revolt) | parties (an elected house) | nobody
* ``weight``: what makes one person's vote heavier than another's?
    one (nothing) | coins (1 + your wealth) | liquid (everyone who delegated to you) |
    owed (losing: each defeat makes your next vote on a choice count for more)
* ``cost``: what does a vote cost?
    free (one mark a question) | linear (n votes cost n credits) | quadratic (n votes cost n²)
* ``ballot``: what may you say about a choice?
    single (name one) | approval (yes or no to each) | signed (for or against each) |
    score (a grade each, 0..5) | ranked (an order) | market (bets on how well each option
    turns out) | standing (a long-run pull toward goals: conviction voting, platforms)
* ``count``: how do ballots settle a choice?
    most | runoff (Hare on ranks, STAR on grades) | pairwise (Condorcet, by Schulze's
    method) | median (majority judgement) | lottery (one ballot, drawn); and by name only (see
    ``OPTIONS``) veto | plurality_veto | split_cycle | whatever you ``count.register``
* ``budget``: which projects get funded?
    net (support minus opposition) | equal_shares (everyone holds 1/n of the budget) |
    conviction (support that builds up while it lasts) | platform (what the parties stand for)
* ``check``: what can stop a decision?
    none | quorum | groups (a double majority: people and groups) | consensus (any single
    objection) | senate (one member per group may strike out what the house passes)

and says which decisions are treated specially:

* ``by_lot``: motions of which one question, drawn at random, passes every round anyway
* ``closed``: decisions that are not put to the vote at all

``Settings`` holds the numbers. Everything here is static: changing it recompiles.
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass

from . import count as counting

# The standing menu. Clients build their own menus from it, so new answers don't go in here
# unasked: a count can be any name in ``count.COUNTERS``.
OPTIONS = {
    "voters": ("all", "jury", "panel", "dictator", "parties", "nobody"),
    "weight": ("one", "coins", "liquid", "owed"),
    "cost": ("free", "linear", "quadratic"),
    "ballot": ("single", "approval", "signed", "score", "ranked", "market", "standing"),
    "count": ("most", "runoff", "pairwise", "median", "lottery"),
    "budget": ("net", "equal_shares", "conviction", "platform"),
    "check": ("none", "quorum", "groups", "consensus", "senate"),
}
OFFICES = ("jury", "panel", "dictator")     # a few hold office; State.office says who


@dataclass(frozen=True)
class Mechanism:
    voters: str = "all"
    weight: str = "one"
    cost: str = "free"
    ballot: str = "single"
    count: str = "most"
    budget: str = "net"
    check: str = "none"
    by_lot: tuple = ()
    closed: tuple = ()

    @property
    def direct(self) -> bool:
        """Do people vote on the questions themselves?"""
        return self.voters in ("all",) + OFFICES

    @property
    def senate(self) -> bool:
        return self.check == "senate"

    @property
    def priced(self) -> bool:
        """Do votes cost credits (so that you can cast several on one question)?"""
        return self.cost != "free" and self.direct

    def price(self, votes):
        """Credits for ``votes`` on one question."""
        return abs(votes) if self.cost == "linear" else votes ** 2

    def problem(self):
        """Why this combination can't work, or None."""
        for name, options in OPTIONS.items():
            if getattr(self, name) not in options and not (name == "count" and self.count in counts()):
                return f"Unknown {name} rule {getattr(self, name)!r}."
        if self.voters == "nobody":
            if self != Mechanism(voters="nobody", by_lot=self.by_lot, closed=self.closed):
                return "Where nobody votes, there is nothing to say about votes."
            return None
        if self.voters == "parties":
            if (self.weight, self.cost, self.ballot, self.budget) != ("one", "free", "standing", "platform"):
                return "A house of parties votes its platforms: one member, one vote."
            return None if self.check in ("none", "senate") else "A house can only be checked by a senate."
        if self.budget == "platform":
            return "Only a house of parties has platforms."
        if self.check == "senate":
            return "A senate needs a house to check."
        if (self.ballot == "standing") != (self.budget == "conviction"):
            return "Conviction voting covers choices and budgets together, or neither."
        if self.budget == "conviction" and (self.weight, self.cost, self.check) != ("one", "free", "none"):
            return "Conviction voting has its own currency: everyone stakes the same tokens, and time is the check."
        if (self.count, self.ballot) not in counting.COUNTERS and (self.count, self.ballot) != ("most", "market"):
            return "That way of counting can't be used on that kind of ballot."
        if self.weight == "liquid" and self.voters != "all":
            return "Votes can only be delegated where everyone may vote."
        if self.weight == "owed" and self.ballot not in ("single", "approval", "signed"):
            return "To owe the losers, the ballot has to show who lost: name options, or say yes or no to them."
        if self.weight in ("coins", "owed") and self.voters == "dictator":
            return "A dictator's vote needs no extra weight."
        if self.check == "consensus" and self.ballot != "signed":
            return "Consensus needs a ballot that can say no: use for or against."
        return None


@dataclass(frozen=True)
class Settings:
    """The numbers a mechanism runs on. Each says which answers read it."""
    attention: int = 3                  # questions a voter can take up per round
    # --- offices: jury, panel, senate (and a dictator's attention)
    jury_size: int = 5
    panel_size: int = 3                 # a panel or a senate
    office_attention: int = 12          # ...of those who hold office, and the most a delegate can gather
    term: int = 4                       # rounds between juries or elections
    revolt: float = 0.5                 # share of the others needed to depose a dictator
    # --- parties
    parties: int = 5
    house: int = 5                      # seats, before any overhang
    threshold: float = 0.05             # vote share for list seats (unless a group's seat is won)
    # --- conviction: y <- decay * y + stake; a project passes when its conviction reaches
    #     weight * supply / ((max_ratio - cost / budget)^2 (1 - decay))
    stake_tokens: int = 12
    half_life: float = 2.0              # rounds for conviction to halve
    cv_weight: float = 0.006
    cv_max_ratio: float = 0.9           # nothing asking for more than this share of the budget passes
    # --- market
    max_shares: int = 5
    market_depth: float = 12.0          # LMSR liquidity b: shares to move the log-odds by one
    market_prior: float = 0.4
    # --- quorum
    quorum: float = 0.2                 # share of the voting weight that must touch a question


def counts():
    """Every way of counting there is a name for, registered ones included."""
    return tuple(dict.fromkeys(name for name, _ in counting.COUNTERS))


@functools.lru_cache(maxsize=None)
def legal(counts=OPTIONS["count"]):
    """Every combination of answers that works, in a fixed order. By default only those on the
    standing menu: ``legal(polity.counts())`` for all."""
    menu = OPTIONS | {"count": counts}
    return tuple(m for m in (Mechanism(*x) for x in itertools.product(*menu.values())) if m.problem() is None)


NAMED = {
    "direct_qv": Mechanism(cost="quadratic", ballot="signed"),
    "direct_majority": Mechanism(),
    "sortition": Mechanism(voters="jury", cost="quadratic", ballot="signed"),
    "mmp": Mechanism(voters="parties", ballot="standing", budget="platform"),
    "autocracy": Mechanism(voters="nobody"),
    # --- other ways to count
    "approval": Mechanism(ballot="approval"),
    "score": Mechanism(ballot="score"),
    "star": Mechanism(ballot="score", count="runoff"),
    "judgement": Mechanism(ballot="score", count="median"),
    "borda": Mechanism(ballot="ranked"),
    "hare": Mechanism(ballot="ranked", count="runoff"),
    "condorcet": Mechanism(ballot="ranked", count="pairwise"),
    "lottery": Mechanism(count="lottery"),
    "perpetual": Mechanism(weight="owed", ballot="approval"),
    # --- other sources of power
    "cumulative": Mechanism(cost="linear", ballot="signed"),
    "panel": Mechanism(voters="panel", cost="quadratic", ballot="signed"),
    "liquid": Mechanism(weight="liquid"),
    "plutocracy": Mechanism(weight="coins"),
    "dictator": Mechanism(voters="dictator"),
    # --- other ways to spend, and other clocks
    "equal_shares": Mechanism(ballot="approval", budget="equal_shares"),
    "conviction": Mechanism(ballot="standing", budget="conviction"),
    "futarchy": Mechanism(ballot="market"),
    # --- checks and balances
    "bicameral": Mechanism(voters="parties", ballot="standing", budget="platform", check="senate"),
    "double_majority": Mechanism(check="groups"),
    "consensus": Mechanism(ballot="signed", check="consensus"),
}

# Named systems that use counts from outside the standing menu.
EXTRA = {
    "veto": Mechanism(ballot="ranked", count="veto"),
    "plurality_veto": Mechanism(ballot="ranked", count="plurality_veto"),
    "split_cycle": Mechanism(ballot="ranked", count="split_cycle"),
}
