"""The library on its own: a schema that has nothing to do with buses."""
import ast
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import polity
from polity import EXTRA, KEEP, NAMED, OPTIONS, Choice, Dial, Fund, Mechanism, Motion, Polity, Schema, Settings, legal, load, sincere

KEY = jax.random.PRNGKey(0)
COOP = Path(__file__).parents[1] / "examples" / "coop.toml"
N = 12
GROUPS = tuple(i // 4 for i in range(N))
# two choices (one with goals), two funds and two dials: more of everything than the bus has
TOWN = Schema(N, (Choice("mayor", 4), Fund("parks", 3, cost=2.0), Choice("route", 3, goals=6), Fund("roads", 5, cost=4.0),
                  Motion("inquiry", 3), Motion("recall", needs="majority"), Dial("rates"), Dial("speed")), GROUPS)
LARGE = Settings(attention=50, office_attention=50)


def cast(p, ballot=None, **marks):
    """A ballot with {decision: {(voter, option): votes}} filled in."""
    b = ballot or p.blank()
    new = dict(b.marks)
    for name, cells in marks.items():
        x = np.array(new[name])
        for at, v in cells.items():
            x[at] = v
        new[name] = jnp.array(x)
    return b._replace(marks=new)


def everyone(option, votes=1, who=range(N)):
    return {(i, option): votes for i in who}


def run(p, b, ctx=None, state=None):
    ctx = p.context(credits=jnp.full(N, 100)) if ctx is None else ctx
    return p.decide(KEY, p.init(KEY) if state is None else state, b, ctx)


# ------------------------------------------------------------------ the boundary

def test_the_library_imports_nothing_but_jax():
    allowed = {"__future__", "dataclasses", "functools", "itertools", "jax", "pathlib", "tomllib", "typing"}
    for f in Path(polity.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                assert {a.name.split(".")[0] for a in node.names} <= allowed, f.name
            elif isinstance(node, ast.ImportFrom) and not node.level:
                assert node.module.split(".")[0] in allowed, f.name


# ------------------------------------------------------------------ the schema

def test_a_schema_loads_from_a_file():
    s = load(COOP, voters=6)
    assert [type(d) for d in s.decisions] == [Choice, Fund, Motion, Motion, Dial]
    assert s["colour"].n == 4 and s["colour"].labels[1] == "sea green" and s["works"].cost == 4.0
    assert s["chair"].needs == "majority" and s.n_groups == 1
    assert hash(s) == hash(load(COOP, voters=6))


def test_sizes_can_be_named_in_the_file_and_given_later():
    raw = {"decision": [{"name": "road", "kind": "choice", "options": "roads", "goals": "places"},
                        {"name": "fix", "kind": "fund", "cost": "price"}]}
    s = load(raw, voters=3, roads=4, places=9, price=2.5)
    assert (s["road"].n, s["road"].goals, s["fix"].cost) == (4, 9, 2.5)
    with pytest.raises(ValueError, match="no size of that name"):
        load(raw, voters=3)


@pytest.mark.parametrize("row", [{"name": "x", "kind": "poll"}, {"kind": "dial"}, {"name": "x", "kind": "dial", "cost": 3},
                                 {"name": "x", "kind": "motion", "needs": "most"}, {"name": "x", "kind": "dial", "options": 2},
                                 {"name": "x", "kind": "choice", "options": 0}])
def test_a_bad_schema_is_refused(row):
    with pytest.raises(ValueError):
        load({"decision": [row]}, voters=3)


def test_names_must_be_unique_and_groups_must_fit():
    with pytest.raises(ValueError):
        Schema(3, (Dial("a"), Choice("a", 2)))
    with pytest.raises(ValueError):
        Schema(3, (Dial("a"),), (0, 1))


def test_a_mechanism_must_work_and_fit_the_schema():
    for bad in (Mechanism(check="senate"), Mechanism(by_lot=("rates",)), Mechanism(closed=("nothing",))):
        with pytest.raises(ValueError):
            Polity(TOWN, bad)
    assert all(m.problem() is None for m in NAMED.values()) and set(NAMED.values()) <= set(legal())


def test_new_ways_to_count_stay_off_the_standing_menu():
    menu = legal()
    assert {m.count for m in menu} == set(OPTIONS["count"]) and not set(EXTRA.values()) & set(menu)
    assert set(EXTRA.values()) <= set(legal(polity.counts())) and set(menu) < set(legal(polity.counts()))
    assert Mechanism(ballot="single", count="veto").problem() and Mechanism(count="nonsense").problem()


def test_you_can_bring_your_own_count():
    if "antiplurality" not in polity.counts():
        polity.register("antiplurality", "ranked", lambda key, r, w, ok: (w @ (r > 1).astype(jnp.float32)) * ok)
    p = Polity(Schema(3, (Choice("film", 3),)), Mechanism(ballot="ranked", count="antiplurality"))
    b = p.blank()._replace(marks={"film": jnp.array([[3, 2, 1], [3, 2, 1], [1, 2, 3]])})
    _, out, _ = p.decide(KEY, p.init(KEY), b, p.context())
    assert out.support["film"].tolist() == [2, 3, 1]              # nobody's worst
    with pytest.raises(ValueError, match="already"):
        polity.register("most", ("approval",), None)


# ------------------------------------------------------------------ every kind of decision

def test_each_kind_of_decision_is_settled_its_own_way():
    p = Polity(TOWN, Mechanism(), LARGE)
    b = cast(p, mayor=everyone(2, who=range(7)) | everyone(1, who=range(7, 12)), roads=everyone(3) | {(0, 1): -1},
             inquiry={(0, 1): 1}, recall=everyone(0, who=range(6)), rates=everyone(0, -1), speed={(3, 0): 1})
    _, out, receipt = run(p, b)
    x = out.support
    assert bool(receipt.valid.all())
    assert x["mayor"].tolist() == [0, 5, 7, 0] and int(p.pick(KEY, "mayor", out, p.context())) == 2
    assert x["roads"].tolist() == [0, -1, 0, 12, 0] and x["parks"].tolist() == [0, 0, 0]
    assert x["inquiry"].tolist() == [False, True, False]          # one voice is enough...
    assert not bool(x["recall"][0])                               # ...but half is not a majority
    assert float(x["rates"]) == -12 and float(x["speed"]) == 1
    assert int(p.pick(KEY, "route", out, p.context())) == -1      # nobody said anything


def test_a_closed_decision_is_left_undecided():
    p = Polity(TOWN, Mechanism(closed=("rates", "mayor", "roads", "inquiry")), LARGE)
    b = cast(p, rates=everyone(0), speed=everyone(0), mayor=everyone(1), roads=everyone(1), inquiry=everyone(1))
    x = run(p, b)[1].support
    assert float(x["rates"]) == 0 and float(x["speed"]) == 12
    assert not any(bool(x[k].any()) for k in ("mayor", "roads", "inquiry"))


def test_an_option_that_is_not_open_gets_no_votes():
    p = Polity(TOWN, NAMED["hare"], LARGE)
    ctx = p.context(open={"mayor": jnp.array([True, True, False, True])})
    b = cast(p, mayor=everyone(2, 4) | everyone(0, 3))
    _, out, _ = run(p, b, ctx)
    assert int(p.pick(KEY, "mayor", out, ctx)) == 0


def test_two_choices_do_not_share_their_dice():
    p = Polity(Schema(2, (Choice("a", 2), Choice("b", 2))), NAMED["lottery"])
    b = p.blank()._replace(marks={"a": jnp.eye(2, dtype=jnp.int32), "b": jnp.eye(2, dtype=jnp.int32)})

    def draw(k):
        x = p.decide(k, p.init(KEY), b, p.context())[1].support
        return jnp.argmax(x["a"]) == jnp.argmax(x["b"])
    same = float(jax.vmap(draw)(jax.random.split(KEY, 2000)).mean())
    assert same == pytest.approx(0.5, abs=0.05)


def test_ballots_beyond_the_rules_are_void_and_free():
    p = Polity(TOWN, NAMED["direct_qv"])                          # three questions, and 9 credits
    b = cast(p, mayor={(0, 0): 3, (1, 0): 4, (2, 0): 1}, roads={(2, 0): 1, (2, 1): 1, (2, 2): 1})
    _, out, receipt = run(p, b, p.context(credits=jnp.full(N, 9)))
    assert receipt.valid[:3].tolist() == [True, False, False] and receipt.cost[:3].tolist() == [9, 0, 0]
    assert float(out.support["mayor"][0]) == 3 and float(out.support["roads"].sum()) == 0


# ------------------------------------------------------------------ mechanisms that remember, and checks

def test_checks_block_or_leave_open():
    signed = lambda check: Polity(TOWN, Mechanism(ballot="signed", check=check), LARGE)      # noqa: E731
    b = cast(signed("none"), roads=everyone(0, who=range(4)) | everyone(1) | {(5, 1): -1}, speed=everyone(0) | {(1, 0): -1},
             mayor=everyone(0) | {(3, 0): -1})
    free, veto, double = (run(signed(c), b)[1] for c in ("none", "consensus", "groups"))
    assert free.support["roads"][:2].tolist() == [4, 10]
    assert veto.support["roads"][:2].tolist() == [4, -1] and bool(veto.struck["roads"][1])
    assert float(veto.support["speed"]) == 0 and bool(veto.struck["mayor"])
    assert double.support["roads"][:2].tolist() == [0, 10]        # one group's pet project fails


def test_conviction_builds_up_on_goals_and_is_spent_when_they_are_met():
    p = Polity(TOWN, NAMED["conviction"], LARGE)
    b = p.blank()
    b = b._replace(goals=b.goals | {"route": b.goals["route"].at[0, 4].set(6)})
    pull = jnp.zeros((3, 6)).at[1, 4].set(1.0)                    # only option 1 serves goal 4
    ctx = p.context(pull={"route": pull})
    s, out, _ = run(p, b, ctx)
    s, out2, r = p.decide(KEY, s, p.blank(), ctx)                 # the stake stands without another vote
    assert int(p.pick(KEY, "route", out, ctx)) == 1
    assert float(out2.support["route"][1]) == pytest.approx(6 * (1 + p.decay)) and int(s.stakes["route"][0, 4]) == 6
    s, _ = p.close(KEY, s, r.ballot, ctx, chosen={"route": 1}, reached={"route": jnp.arange(6) == 4})
    assert float(s.conviction["route"][4]) == 0 and int(s.stakes["route"][0, 4]) == 6


def test_delegations_carry_votes_from_the_next_round():
    p = Polity(TOWN, NAMED["liquid"], LARGE)
    s = p.init(KEY)
    b = p.blank()._replace(delegate=jnp.full(N, KEEP, jnp.int32).at[1].set(0).at[2].set(1))
    s, _, r = p.decide(KEY, s, b, p.context())
    s, _ = p.close(KEY, s, r.ballot, p.context(turn=1))
    assert p.weights(s, p.context())[:4].tolist() == [3, 0, 0, 1]


@pytest.mark.parametrize("name", ["panel", "bicameral"])
def test_every_group_gets_its_turn_on_a_panel(name):
    groups = tuple(i // 4 for i in range(20))                     # five groups of four, for three seats
    p = Polity(Schema(20, (Choice("x", 2),), groups), NAMED[name])
    here = jnp.arange(20) != 0

    def draw(present):
        office = jax.vmap(lambda k: p.new_office(k, present))(jax.random.split(KEY, 3000))
        return np.array(office).reshape(3000, 5, 4)
    seats = draw(jnp.ones(20, bool))
    assert (seats.sum((1, 2)) == 3).all() and seats.sum(2).max() == 1           # full, and spread out
    assert np.allclose(seats.any(2).mean(0), 3 / 5, atol=0.04)                  # every group equally often
    assert np.allclose(seats.mean(0), 3 / 20, atol=0.03)                        # and every member of it
    seven = Polity(p.schema, p.mechanism, Settings(panel_size=7))
    many = np.array(jax.vmap(lambda k: seven.new_office(k, here))(jax.random.split(KEY, 200))).reshape(200, 5, 4).sum(2)
    assert (many.sum(1) == 7).all() and many.min() == 1 and many.max() == 2     # nobody has two before all have one
    assert not draw(here)[:, 0, 0].any()                                        # absentees aren't drawn


def test_losers_are_owed_more_until_they_win():
    p = Polity(Schema(3, (Choice("film", 2),)), NAMED["perpetual"])
    b = p.blank()._replace(marks={"film": jnp.array([[1, 0], [1, 0], [0, 1]])})
    s, shown = p.init(KEY), []
    for t in range(6):
        ctx = p.context(turn=t)
        s, out, r = p.decide(jax.random.PRNGKey(t), s, b, ctx)
        film = p.pick(KEY, "film", out, ctx)
        shown.append(int(film))
        s, _ = p.close(KEY, s, r.ballot, ctx._replace(turn=ctx.turn + 1), chosen={"film": film})
    assert shown[0] == 0 and sum(shown) == 2                      # a third of the films, for a third of the people


# ------------------------------------------------------------------ simulated voters, everywhere

def values(p, key):
    ks = iter(jax.random.split(key, 20))
    return {d.name: 4 * jax.random.normal(next(ks), (N, d.n)) for d in p.schema.decisions}, \
        {"route": jax.random.normal(next(ks), (N, 6))}


def play(p, key, rounds=6):
    """A few rounds; returns (were all ballots valid?, how much was decided)."""
    vals, goals = values(p, key)

    def body(s, t):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, t), 3)
        ctx = p.context(turn=t, credits=jnp.full(N, 25), wealth=jnp.arange(N) * 1.0,
                        pull={"route": jax.random.normal(k3, (3, 6))},
                        budget={"parks": jnp.float32(9.0), "roads": jnp.float32(9.0)})
        s, out, r = p.decide(k2, s, sincere(k1, p, s, ctx, vals, goals=goals), ctx)
        s, _ = p.close(k3, s, r.ballot, ctx._replace(turn=ctx.turn + 1),
                       chosen={n: p.pick(k3, n, out, ctx) for n in ("mayor", "route")},
                       passed={n: out.support[n] > 0 for n in ("parks", "roads", "inquiry")})
        return s, (r.valid.all(), sum((x != 0).sum() for x in out.support.values()))
    _, (ok, decided) = jax.lax.scan(body, p.init(key), jnp.arange(rounds))
    return ok.all(), decided.sum()


LEGAL = [m for m in legal() if m.voters != "nobody"]


@pytest.mark.parametrize("m", [*NAMED.values(), *EXTRA.values(), *(LEGAL[i * 7919 % len(LEGAL)] for i in range(24))],
                         ids=lambda m: "-".join(getattr(m, f) for f in OPTIONS))
def test_every_mechanism_runs_any_schema(m):
    p = Polity(TOWN, m)
    ok, decided = jax.jit(jax.vmap(lambda k: play(p, k)))(jax.random.split(KEY, 4))
    assert bool(ok.all())                                         # simulated voters never break the rules
    assert int(decided.sum()) == 0 if m.voters == "nobody" else bool((decided > 0).all())


@pytest.mark.parametrize("kind", [Choice("only", 3), Choice("only", 1), Fund("only", 2), Motion("only"), Dial("only")],
                         ids=["choice", "one option", "fund", "motion", "dial"])
def test_a_schema_can_be_a_single_decision(kind):
    for m in (*NAMED.values(), *EXTRA.values()):
        p = Polity(Schema(6, (kind,)), m)
        ctx, s = p.context(credits=jnp.full(6, 9)), p.init(KEY)
        b = sincere(KEY, p, s, ctx, {"only": jnp.ones((6, kind.n)) + jnp.arange(kind.n)})
        s, out, r = p.decide(KEY, s, b, ctx)
        p.close(KEY, s, r.ballot, ctx)
        assert bool(r.valid.all()) and set(out.support) == {"only"}
