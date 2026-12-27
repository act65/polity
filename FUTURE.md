# Future work: eight more questions

A primer, not a plan. A `Mechanism` answers seven questions, about how votes become a decision
(`voters`, `weight`, `cost`, `ballot`, `count`, `budget`, `check`). These eight are about what surrounds the
vote, and every polity answers each of them whether or not its designer noticed.

They came out of Ballot Bus, a game in which a political system is a charter of nine answers (its own
repo; see `docs/metaphor.md` there). Nine wasn't enough: the engine had quietly fixed an answer to
every question below.

| | Question | Some answers | Where it would go |
|---|---|---|---|
| 1 | What happens if nobody decides? | status quo, an official, a random member, ask again | an answer per `Decision`; today an undecided one is left to the caller |
| 2 | Who sets the agenda? | anyone, a chair, a lot, a petition, a stake | begun: `agenda.py` writes ballots of plans, by lot or by design. Not yet for a plain `Choice` |
| 3 | How big a majority? | half, two-thirds, all; of those voting or of everyone | `Motion.needs`, which knows only `any` and `majority` |
| 4 | Who can see your vote? | nobody, everybody, only afterwards, only your delegator | new: what `voters.py` gets to observe |
| 5 | Can the rules change the rules? | never, by the same rule, by a harder one | new: a decision whose subject is the mechanism (static today: changing it recompiles) |
| 6 | Who gets a vote at all? | all present, members, those affected, after a wait | `Context.present`, which the caller sets |
| 7 | How is the executive hired and fired? | election, lot, appointment, recall, fixed term | the caller's business today; Ballot Bus's Operator is an example |
| 8 | How far ahead does a vote reach, and how long does it bind? | one step or several; until the next vote, or for a term | **built:** `Horizon` |

## The eight

**1. The default.** When a vote ties, misses quorum or is never held, something still happens. Whoever
owns that something has power in proportion to how often votes fail. `Polity.pick` breaks ties
by lot and returns -1 when nobody decided. *First experiment:* hold the voting rule fixed, vary the default, and measure how much of the
outcome the default explains as voters' attention falls.

**2. The agenda.** With majority rule and more than one dimension, whoever orders the votes can often steer
the result (McKelvey 1976); a monopoly proposer gets more than the median voter wants (Romer and
Rosenthal 1978). The schema arrives from nowhere at present. *First experiment:* the same voters under
different proposers; measure the distance from the outcome to the median. `code/ballot/duplicates.py` in govern-mechanisms
already studies one agenda attack, padding with near-copies. Holographic consensus is an answer to this
question more than to any of the mechanism's seven.

**3. The threshold.** Protects minorities, and also whatever happens to be the status quo, so it can't be
judged apart from question 1. Abstentions matter as much as the fraction: two-thirds *of whom?*
*First experiment:* sweep the threshold against harm to the losing side and proposals passed.

**4. Secrecy.** A vote others can verify can be bought or punished; a vote nobody can see can't be held to
account. Voters want the first, and usually want the opposite for representatives. Delegation makes it
sharper, since a delegate is both. *First experiment:* add a briber who pays only for votes it can check,
and find the price of an outcome under each disclosure rule.

**5. Amendment.** The rule for changing rules is what makes a mechanism last. Some rules would vote
themselves out: Barberà and Jackson (2004) call those that wouldn't *self-stable*. *First experiment:* let a population vote
between two mechanisms, using each in turn, and look for fixed points and cycles. This is also the
composition question in govern-mechanisms' `plan.md` §5, item 6.

**6. The boundary.** `Context.present` filters a fixed list of voters. The harder version is who is on the
list: a vote can't settle who may vote without an answer already in hand. Joining and leaving belong
here too, and so does ragequit. *A caution from the game:* letting simulated passengers move to better-run
buses moved them (gains in riders and average score correlated at 0.53), but left the average score about the same (74.5
against 73.7, 24 simulated days). Exit isn't automatically a cure.

**7. The executive.** Decisions are carried out by someone with their own interests, less information
flowing back, and a job to keep. Voting well over a dishonest executive achieves little. The levers are
selection, audit and removal. *First experiment:* a principal-agent model where voters split scarce
attention between deciding and auditing.

**8. The horizon.** A parliament elected for four years decides a bundle, and all of it is open again on election day; a vote at every step can't
say "this, but only if that follows". `Horizon` has three dials for it: how many steps a vote covers, how many it settles, and who writes the
ballot when there are too many plans to list. It touches question 6 as much as question 2: those who chose step four may have left by then, and those who have
arrived are bound by it. Two things Ballot Bus found out: a designer of ballots that is told to lose little learns to steer, by leaving things off early questions; and one
that works from what people usually want does worse than none. A rolling plan, or a fitted ballot (which settles less at once if in doubt), can also put a costly first step off for ever,
whenever tomorrow looks as good as today. *First experiment:* reach 1 to 5 against binding 1 to 5, with voters who come and go at different rates, and a planner told the truth as the
yardstick (`examples/walk.py` is a sketch of it). *Then with liars:* does it pay to put forward a plan you don't mean? *Relatives, unchecked:* time
inconsistency (Kydland and Prescott 1977), multiple elections (Brams, Kilgour and Zwicker 1998), storable votes (Casella 2005).

## Two gaps of a different kind

- **One mechanism per organisation.** Real constitutions use different rules for different matters
  (budgets, appointments, amendments). This needs a mechanism per `Decision`.
- **Quiet numbers.** Quorum, term length, jury size and attention are design choices as much as the named
  rules are. They are all in `Settings`; nobody has swept them.
- **One price.** Every project in a fund costs the same. Letting costs differ changes equal shares and conviction.

## Is that all of them?

There's no proof of completeness, but Ostrom's seven kinds of institutional rule (*Understanding Institutional
Diversity*, 2005) make a useful checklist. Roughly:

| Ostrom's rule | Covered by |
|---|---|
| Boundary: who is in | `Context.present`; question 6 |
| Position: what roles exist | question 7 |
| Choice: what each role may do | `voters`, `ballot`; question 2 |
| Aggregation: how actions combine | `weight`, `count`, `budget`, `check`; questions 1 and 3 |
| Information: who knows what | question 4 |
| Payoff: who gains and pays | `cost`; otherwise missing (taxes, sanctions) |
| Scope: what may be decided at all | mostly missing (rights, protected matters; `closed` is a start); question 5 touches it |

## Where to start

Question 3 is the smallest: let `Motion.needs` be a fraction. Questions 1 and 3
together make a small, complete study. Question 5 is the most interesting and needs the others first.

*References are from memory and haven't been checked against the sources. Check them before citing.*
