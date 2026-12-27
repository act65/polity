# polity

Collective decisions as pure JAX functions. You describe **what** has to be decided, choose **how**,
and get back what was decided. The library doesn't know what the decisions are about, and it never
acts on them: that is your program's job.

It began as the political systems of [Ballot Bus](https://github.com/act65/ballot-bus), which is now one client of
it, and it supersedes `code/govern` in [govern-mechanisms](https://github.com/act65/govern-mechanisms).

## 1. What has to be decided: a schema

A TOML file (or the same thing built in Python). [`examples/coop.toml`](examples/coop.toml) is a housing co-op:

```toml
[[decision]]
name = "colour"
kind = "choice"
options = ["ochre", "sea green", "brick", "leave it"]

[[decision]]
name = "works"
kind = "fund"
options = ["bike shed", "solar panels", "new boiler"]
cost = 4.0
```

| kind | what happens | fields |
|---|---|---|
| `choice` | exactly one of the options | `options`, `goals` |
| `fund` | any number of projects, at the same cost each, out of a budget | `options`, `cost` |
| `motion` | yes, or nothing; `options` of them, separately | `options`, `needs` = `any` or `majority` |
| `dial` | up, down, or stay | |

All take a `name` and an optional `ask` (the question, in words). `options` is a list of labels, a number,
or the name of a size that you supply on loading, so one file can serve many sizes:

```python
schema = polity.load("decisions.toml", voters=20, groups=[...], roads=4, places=16)
```

`goals` is for a choice whose options change meaning every round. The roads out of here differ at each
stop, but the places they lead toward don't, so long-running stakes and party platforms attach to places.

## 2. How: a mechanism

```python
polity.NAMED["hare"]                                                # 25 named systems
polity.Mechanism(weight="liquid", cost="quadratic", ballot="signed")  # or answer the questions yourself
```

Seven questions: `voters`, `weight`, `cost`, `ballot`, `count`, `budget`, `check`. The answers are listed in
[`mechanism.py`](src/polity/mechanism.py). `Mechanism.problem()` says why a combination can't work, and
`legal()` lists those that can. `polity.EXTRA` has named systems that count in ways not on the standing menu, such as the proportional veto core.
Two more fields name decisions: `closed` (not put to the vote) and `by_lot`
(motions of which one, drawn at random, passes anyway). `Settings` holds the numbers: quorum, term, jury size and so on.

**Bring your own count.** A counting rule is a function from ballots to support, and registering one is enough to use it anywhere:

```python
polity.register("antiplurality", "ranked", lambda key, r, w, ok: (w @ (r > 1)) * ok)      # fewest last places
polity.Mechanism(ballot="ranked", count="antiplurality")
```

New answers never join `polity.OPTIONS` or `legal()` by themselves, because clients build menus from those;
`legal(polity.counts())` has them all.

## 3. A round

```python
p = polity.Polity(schema, polity.NAMED["direct_qv"])
state = p.init(key)

ctx = p.context(turn=t, credits=credits, budget={"works": 10.0})     # what it needs to know about your world
state, outcome, receipt = p.decide(key, state, ballot, ctx)
colour = p.pick(key, "colour", outcome, ctx)                         # -1: nobody decided
credits = credits - receipt.cost
...                                                                  # you act
state, revolt = p.close(key, state, receipt.ballot, ctx._replace(turn=ctx.turn + 1),
                        chosen={"colour": colour}, passed={"works": built})
```

A `Polity` is hashable and static; everything else is a pytree of fixed shapes, so rounds can be jitted,
vmapped and scanned.

**What stays with you:** what happens when nobody decides, paying for what passed (support is a priority order, not
a spending plan), the credit accounts, and who is present.

## Simulated voters

`polity.sincere(key, p, state, ctx, values)` turns what each option is worth to each voter into an honest
ballot of whatever kind the mechanism uses. `python examples/coop.py` holds one meeting under every named mechanism.

## Limits

- One mechanism covers the whole schema: all choices share a ballot and a count.
- Every project in a fund costs the same.
- Voters are myopic and honest. Nothing here simulates strategy.

## Where it's going, and what it's for

* [`docs/MECHANISMS.md`](docs/MECHANISMS.md): a review of mechanisms it doesn't have yet, and patterns that would generate more.
* [`TODO.md`](TODO.md): what to build next. [`FUTURE.md`](FUTURE.md): the questions about what surrounds a vote.
* [`polity-lab`](https://github.com/act65/polity-lab), a repository of its own: what each mechanism is like. Properties with definitions, how they
  scale, famous paradoxes as worked examples, and a page to explore every legal mechanism.

## Tests

`pip install -e ".[test]" && python -m pytest`
