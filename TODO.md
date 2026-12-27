# TODO

Reasons and sources are in [`docs/MECHANISMS.md`](docs/MECHANISMS.md); the larger questions are in [`FUTURE.md`](FUTURE.md).
**S** is one function or preset, **M** adds state or a field, **L** changes the shape of the library.

## Mechanisms

- [x] S  Proportional veto core (`veto`), plurality veto, Split Cycle
- [x] S  A registry, so that a new count needs no change to the library (`polity.register`)
- [ ] S  `Motion.needs` as a fraction: supermajorities (FUTURE question 3)
- [ ] S  A dial between `veto` and `plurality_veto`: `eat` with a blend of the two sizes
- [ ] S  Power-mean welfare on grades: total, Nash and worst-off as one rule
- [ ] S  Maximal lotteries
- [ ] S  Delegated votes that fade with every hop (viscous)
- [ ] M  Projects of different costs, for equal shares, greedy and conviction
- [ ] M  Storable votes and karma, by way of a general weight update (below)
- [ ] M  Phragmén, for decisions that arrive one at a time
- [ ] M  Jury size as a function of N; juries with quotas
- [ ] M  Quadratic funding, with and without a discount for connected contributors
- [ ] M  Surprisingly popular: a ballot that also predicts the other ballots

## Slots and patterns

- [ ] M  Registries for `weight`, `voters`, `budget` and `check`, like the one for `count`
- [ ] M  Weight as `f(weight, spent, won)`, with `owed` rewritten as the first instance
- [ ] M  A lottery between two mechanisms
- [ ] L  A mechanism per decision; then *shortlist, then choose*
- [ ] L  A `Division` decision (split a budget), with independent markets
- [ ] L  A `Committee` decision (k of n)
- [ ] L  A step before the vote: deliberation, agenda
- [ ] L  Constraints between decisions

## Horizons (`horizon.py`, `agenda.py`)

- [x] M  Votes on plans of several steps: `reach`, `binds`, and an agenda by lot or by design
- [ ] S  Agendas: a chair, a petition with a threshold, whoever stakes most
- [ ] M  Goals for plans, so that standing stakes and party platforms can pull on them (today they are on the slate's lines, which mean something else every round)
- [ ] M  Recall: a way to reopen what is settled, by a bigger majority than settled it
- [ ] M  Horizons for funds, not only choices

## Fixes

- [x] S  Panels and senates always seated the same groups when there were more groups than seats
- [ ] S  `sincere` settles a voter's own ties by the order of the options (`_ranks`, `argmax`), which favours whatever is listed
      first when many are indifferent. Toss a coin or allow equal ranks; Ballot Bus's results would change, so check them
- [ ] S  Indifferent voters can't leave options unranked, so nobody simulated ever casts a truncated ballot

## Research

Measuring mechanisms is [`polity-lab`](https://github.com/act65/polity-lab)'s job, and its todos are there.
