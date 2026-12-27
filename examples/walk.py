"""A walking club that decides at every junction, with votes that reach one step or several, and bind for one or several.

    python examples/walk.py

Nine huts, three ways on from each, and people who would each love to see some of them. A few swap places with newcomers after every step, so a
long commitment is made by people who have left. Prints what a step is worth to the average walker who is there for it.
"""
import jax
import jax.numpy as jnp

from polity import Choice, Horizon, Mechanism, Polity, Schema, plans, sincere

N, HUTS, WAYS, STEPS, WALKS = 24, 9, 3, 30, 60
MECHANISM = Mechanism(ballot="score")


def walk(key, horizon, leaving):
    polity = Polity(Schema(N, (Choice("way", horizon.size(WAYS)),)), MECHANISM)
    k_map, k_people, k_init, k_steps = jax.random.split(key, 4)
    leads = jax.vmap(lambda k: jax.random.permutation(k, HUTS)[:WAYS])(jax.random.split(k_map, HUTS))       # i32[HUTS, WAYS]
    likes = lambda k: jax.random.normal(k, (N, HUTS))                                                       # noqa: E731

    def follow(at, steps):
        """Where a plan leads from hut ``at``, step by step; -1 goes nowhere."""
        return jax.lax.scan(lambda h, s: (jnp.where(s >= 0, leads[h, s], h),) * 2, at, steps)

    def one(carry, key):
        state, queue, at, taste = carry
        k = jax.random.split(key, 7)
        end = follow(at, queue.settled)[0]                                       # judge plans from where what is settled will lead
        huts = [jax.vmap(lambda p: follow(end, p)[1])(plans(WAYS, j)) for j in range(1, horizon.reach + 1)]
        values = [taste[:, h].sum(2) for h in huts]
        slate = horizon.slate(k[0], values, meant=queue.meant)
        ctx = polity.context(open={"way": slate.ok})
        ballot = sincere(k[1], polity, state, ctx, {"way": slate.worth(values)})
        state, outcome, _ = polity.decide(k[2], state, ballot, ctx)
        winner = polity.pick(k[3], "way", outcome, ctx)
        step, queue = horizon.advance(horizon.settle(queue, horizon.steps(slate, winner, WAYS)))
        at = follow(at, step[None])[0]
        got = taste[:, at].mean()
        taste = jnp.where(jax.random.uniform(k[4], (N, 1)) < leaving, likes(k[5]), taste)
        return (state, queue, at, taste), got
    start = polity.init(k_init), horizon.start(), jnp.int32(0), likes(k_people)
    return jax.lax.scan(one, start, jax.random.split(k_steps, STEPS))[1].mean()


if __name__ == "__main__":
    keys = jax.random.split(jax.random.PRNGKey(0), WALKS)
    print(f"{'who leaves, every step':32}" + "".join(f"{x:>8.0%}" for x in (0.0, 0.2, 0.5)))
    for horizon in (Horizon(), Horizon(3, 1), Horizon(3, 3), Horizon(3, 1, "lot"), Horizon(3, 3, "lot"), Horizon(3, 3, "fitted")):
        run = jax.jit(jax.vmap(lambda k, q, h=horizon: walk(k, h, q), (0, None)))
        print(f"reach {horizon.reach}, binds {horizon.binds}, agenda {horizon.agenda:8}" + " " * 3
              + "".join(f"{float(run(keys, q).mean()):8.3f}" for q in (0.0, 0.2, 0.5)))
