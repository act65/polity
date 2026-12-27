"""Collective decisions as pure JAX functions.

    schema.py     what has to be decided, and by how many people (data; loads from TOML)
    mechanism.py  how: a mechanism is a set of answers to a few questions (data)
    polity.py     the two together: ballots in, outcomes out
    count.py      ways of counting a ballot on one choice
    voters.py     simulated voters: values in, sincere ballots out
    horizon.py    how many steps one vote covers, and how many it settles
    agenda.py     who writes the ballot, when there are more plans than fit on it
"""
from . import agenda
from .count import register
from .horizon import HORIZONS, Horizon, Queue, horizons, plans
from .mechanism import EXTRA, NAMED, OPTIONS, Mechanism, Settings, counts, legal
from .polity import KEEP, Ballot, Context, Outcome, Polity, State
from .schema import Choice, Dial, Fund, Motion, Schema, load
from .voters import Style, sincere

__all__ = ["Ballot", "Choice", "Context", "Dial", "EXTRA", "Fund", "HORIZONS", "Horizon", "KEEP", "Mechanism", "Motion", "NAMED",
           "OPTIONS", "Outcome", "Polity", "Queue", "Schema", "Settings", "State", "Style", "agenda", "counts", "horizons", "legal",
           "load", "plans", "register", "sincere"]
