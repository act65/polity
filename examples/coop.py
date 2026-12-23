"""One meeting of a housing co-op, held again under every named mechanism.

    python examples/coop.py
"""
from pathlib import Path

import jax
import jax.numpy as jnp

from polity import NAMED, Polity, load, sincere

FLOORS, PER_FLOOR, FUND = 4, 6, 10.0
N = FLOORS * PER_FLOOR
schema = load(Path(__file__).with_name("coop.toml"), voters=N, groups=[i // PER_FLOOR for i in range(N)])


def tastes(key):
    """What each option is worth to each resident."""
    ks = iter(jax.random.split(key, len(schema.decisions)))
    return {d.name: 3 * jax.random.normal(next(ks), (N, d.n)) for d in schema.decisions}


def meeting(key, mechanism):
    polity = Polity(schema, mechanism)
    k_taste, k_init, k_vote, k_decide, k_tie = jax.random.split(key, 5)
    ctx = polity.context(credits=jnp.full(N, 40), budget={"works": jnp.float32(FUND)})
    state = polity.init(k_init)
    ballot = sincere(k_vote, polity, state, ctx, tastes(k_taste))
    state, outcome, receipt = polity.decide(k_decide, state, ballot, ctx)
    return outcome.support, polity.pick(k_tie, "colour", outcome, ctx)


if __name__ == "__main__":
    colours, works = schema["colour"].labels, schema["works"]
    for name, mechanism in NAMED.items():
        support, colour = meeting(jax.random.PRNGKey(0), mechanism)
        best = sorted((-float(x), label) for x, label in zip(support["works"], works.labels) if x > 0)
        bought = [label for _, label in best][:int(FUND // works.cost)]
        print(f"{name:16} {colours[int(colour)] if colour >= 0 else '(undecided)':12} "
              f"{', '.join(bought) or '(nothing)'}")
