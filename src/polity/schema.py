"""What has to be decided. A ``Schema`` is plain, hashable data: it knows nothing about
how the decisions are made (``mechanism.py``) or what they are about (that is yours).

Four kinds of decision:

* ``Choice``: exactly one of n options happens. Which are open may change every round. If
  the options themselves mean something different each round (the roads out of here), give
  it ``goals``: things that stay put (places), which standing votes and party platforms can
  attach to. ``Context.pull`` then says how far each option serves each goal.
* ``Fund``: any number of n projects happen, each at the same ``cost``, out of a budget.
  Votes may be for or against.
* ``Motion``: n separate questions that can only be answered yes. ``needs="any"`` passes on
  any support at all; ``needs="majority"`` takes more than half of all the voting weight.
* ``Dial``: a number goes up, goes down, or stays.

In a file (see ``load``)::

    [[decision]]
    name = "road"
    kind = "choice"
    options = "roads"        # a number, a list of labels, or the name of a size given to load()
    goals = "places"
    ask = "Which way next?"  # optional, for people
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Decision:
    name: str
    n: int = 1
    labels: tuple = field(default=(), kw_only=True)     # one per option, if they have fixed names
    ask: str = field(default="", kw_only=True)          # the question, in words


@dataclass(frozen=True)
class Choice(Decision):
    goals: int = 0               # 0: the options are the goals

    @property
    def n_goals(self) -> int:
        return self.goals or self.n


@dataclass(frozen=True)
class Fund(Decision):
    cost: float = 1.0


@dataclass(frozen=True)
class Motion(Decision):
    needs: str = "any"           # any | majority


@dataclass(frozen=True)
class Dial(Decision):
    pass


KINDS = {"choice": Choice, "fund": Fund, "motion": Motion, "dial": Dial}


@dataclass(frozen=True)
class Schema:
    voters: int
    decisions: tuple
    groups: tuple = ()           # each voter's group (0, 1, ...); empty: all in one

    def __post_init__(self):
        names = [d.name for d in self.decisions]
        if len(set(names)) != len(names):
            raise ValueError(f"two decisions share a name: {names}")
        if self.groups and len(self.groups) != self.voters:
            raise ValueError(f"{len(self.groups)} groups given for {self.voters} voters")
        for d in self.decisions:
            if d.n < 1:
                raise ValueError(f"{d.name!r} has nothing to decide")
            if isinstance(d, Dial) and d.n != 1:
                raise ValueError(f"{d.name!r}: a dial is one question")
            if isinstance(d, Motion) and d.needs not in ("any", "majority"):
                raise ValueError(f"{d.name!r}: a motion needs 'any' or 'majority', not {d.needs!r}")
            if d.labels and len(d.labels) != d.n:
                raise ValueError(f"{d.name!r}: {len(d.labels)} labels for {d.n} options")

    def __getitem__(self, name) -> Decision:
        for d in self.decisions:
            if d.name == name:
                return d
        raise KeyError(name)

    def of(self, kind) -> tuple:
        return tuple(d for d in self.decisions if isinstance(d, kind))

    @property
    def group_of(self) -> tuple:
        return self.groups or (0,) * self.voters

    @property
    def n_groups(self) -> int:
        return max(self.group_of) + 1

    @property
    def standing(self) -> tuple:
        """Decisions that a long-running stake can be put on, choices last."""
        return self.of(Fund) + tuple(m for m in self.of(Motion) if m.needs == "any") + self.of(Choice)


def load(source, voters: int, groups=(), **sizes) -> Schema:
    """A ``Schema`` from a TOML file (a path) or from the dict one parses to. A string where a
    number is expected is looked up in ``sizes``, so one file can serve every size of problem."""
    if not isinstance(source, dict):
        source = tomllib.loads(Path(source).read_text())

    def number(x, where):
        if isinstance(x, str):
            if x not in sizes:
                raise ValueError(f"{where} is {x!r}, but load() was given no size of that name")
            return sizes[x]
        return x

    out = []
    for row in source.get("decision", []):
        row = dict(row)
        name, kind = row.pop("name", None), row.pop("kind", None)
        if not name or kind not in KINDS:
            raise ValueError(f"a decision needs a name and a kind ({', '.join(KINDS)}): got {name!r}, {kind!r}")
        options = row.pop("options", 1)
        if isinstance(options, list):
            row["labels"], options = tuple(options), len(options)
        unknown = set(row) - {f.name for f in fields(KINDS[kind])}
        if unknown:
            raise ValueError(f"{name!r}: a {kind} has no {', '.join(sorted(unknown))}")
        for f in ("goals", "cost"):
            if f in row:
                row[f] = number(row[f], f"{name!r}: {f}")
        out.append(KINDS[kind](name, number(options, f"{name!r}: options"), **row))
    return Schema(voters, tuple(out), tuple(groups))
