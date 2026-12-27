# The space of mechanisms

A review of rules `polity` doesn't have yet, and of patterns that would generate more. December 2026. The actionable
list is [`TODO.md`](../TODO.md).

**How far to trust the sources.** ● I read the relevant definition in the paper. ○ I read only an abstract or a search
summary. ◌ From memory: check before citing. An older survey with formulas for about 25 rules is in
[ballot-bus](https://github.com/act65/ballot-bus/blob/main/docs/mechanisms-survey.md); this one doesn't repeat it.

## 1. New answers to the seven questions

### Count

| Rule | Idea | Source | Status |
|---|---|---|---|
| Veto by consumption | Everyone eats their worst surviving option at equal speed; the last one left wins. Always in the **proportional veto core** (Moulin 1981): a share *s* of voters can keep out a share *s* of the options | ● [Ianovski & Kondratev](https://arxiv.org/abs/2003.09153), Def. 22 | **built**: `veto` |
| Simultaneous plurality veto | The same, but an option is as big as its first-preference share. Metric distortion 3, the best any deterministic rule on rankings can do | ● [Kizilkaya & Kempe](https://arxiv.org/abs/2305.19632), Alg. 2 | **built**: `plurality_veto` |
| Split Cycle | Drop the weakest win in every majority cycle. Clone-proof and, its authors argue, uniquely immune to spoilers | ● [Holliday & Pacuit](https://arxiv.org/abs/2004.02350), Def. 3.3 | **built**: `split_cycle` |
| Maximal lotteries | The equilibrium of "name an option; most voters prefer mine to yours" | ● [Charikar et al.](https://arxiv.org/abs/2306.17838) | todo |
| Mixtures of rules | With probability *p* use one rule, otherwise another. Maximal lotteries mixed with a second rule reach distortion 2.753, which neither manages alone; a 2026 preprint claims 5/2 by mixing with a veto rule | ● same; ○ [preprint](https://arxiv.org/abs/2608.21202) | todo, see §3 |
| Nash / fair mixing | Pick the lottery that maximises the product of utilities. Strong guarantees for groups; not strategyproof | ○ [Aziz, Bogomolnaia & Moulin](https://arxiv.org/abs/1712.02542) | todo |
| Surprisingly popular | Also ask what others will say; choose what beats expectations. Finds right answers that a minority knows | ◌ Prelec, Seung & McCoy 2017 | todo: a second ballot field |

### Weight

| Rule | Idea | Source |
|---|---|---|
| Storable votes | A vote unused today can be used tomorrow, one for one | ○ [Casella](https://www.nber.org/papers/w9982) |
| Karma | Pay for a win in tokens that go to the others | ○ [Elokda et al.](https://arxiv.org/abs/2207.00495) |
| Viscous delegation | A delegated vote loses a fraction at every hop, which limits super-voters | ○ [on viscous democracy](https://arxiv.org/abs/2405.06698) |
| Competence weights | Log-odds of being right: the optimal weights when there is a right answer and competence is known | ○ Nitzan & Paroush 1982, via [this paper](https://arxiv.org/abs/1312.0451) |
| Degressive (√n) weights for groups | Penrose's rule for assemblies of unequal groups | ◌ Penrose 1946 |

### Budget

| Rule | Idea | Source |
|---|---|---|
| Equal shares with different costs, and utilities | What the present `equal_shares` is a special case of | ● formula in the older survey; ○ [Peters, Pierczyński & Skowron](https://arxiv.org/abs/2008.13276) |
| Phragmén | Voters earn money continuously; a project is bought when its supporters can pay. Suits decisions that arrive one at a time | ○ [sequential decisions](https://arxiv.org/abs/2306.14858) |
| Quadratic funding, with collusion discounts | (Σ√c)², with contributions from connected people counted less | ○ [Miller, Weyl & Erichsen, summary](https://ethresear.ch/t/collusion-resistance-and-plurality-in-quadratic-mechanisms-paper-summary/14545) |
| Moving phantoms / independent markets | Everyone proposes a **split** of the budget; a truthful, proportional median | ○ [Freeman et al.](https://arxiv.org/abs/1905.00457). Needs a new kind of decision, §2 |

### Voters

| Rule | Idea | Source |
|---|---|---|
| Quota sortition | A panel that matches the population on several traits, with everyone's chance as equal as possible | ○ [Flanigan et al. 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8387237/) |
| Two chambers by lot | One jury sets the agenda, another decides | ◌ Bouricius 2013 |
| Lot and election, alternating | The Venetian doge: bribery fails because nobody knows who will decide | see the older survey |

### Check

| Rule | Idea | Source |
|---|---|---|
| Supermajority *q* | 64% rules out majority cycles when opinions are similar enough | ○ [Caplin & Nalebuff 1988](https://ideas.repec.org/a/ecm/emetrp/v56y1988i4p787-814.html) |
| Reality-aware voting | The status quo is always an option, and fake identities are counted against change | ○ [Shahaf, Shapiro & Talmon](https://arxiv.org/abs/1807.11105) |
| Ragequit | The losers may leave with their share | see the older survey |

## 2. New slots

[`FUTURE.md`](../FUTURE.md) has eight questions about what surrounds the vote (default, agenda, threshold, secrecy, amendment,
boundary, executive, horizon). The review adds four about the vote itself.

1. **What kind of thing is decided?** A choice, a fund, a motion and a dial leave out a *division* (split 100% over n
   heads: moving phantoms), a *committee* (k of n: proportional approval, Phragmén) and an *order*. Division is the cheapest.
2. **What happens before the vote?** Deliberation changes the values; every mechanism here takes them as given. A first
   model is averaging with people you listen to. See also statements written by a machine and then voted on:
   [generative social choice](https://arxiv.org/abs/2309.01291) ○ and the "Habermas machine" ○.
3. **What links one decision to the next?** `owed`, standing stakes and credits each do this privately. Linking many
   decisions makes honesty nearly optimal ○ ([Jackson & Sonnenschein 2007](https://ideas.repec.org/a/ecm/emetrp/v75y2007i1p241-257.html)).
4. **Do the answers have to fit together?** Majorities on separate questions can contradict each other (the discursive
   dilemma ○, [Pigozzi 2006](https://www.cambridge.org/core/product/20B1F2C02D888D78EF86131F98059055)). A schema could state
   constraints between decisions.

## 3. Patterns that generate rules

These give families with a dial on them, which is better than one more named rule: a dial can be swept.

* **How big is an option?** `count.eat` takes a `capacity`. Equal sizes give the veto core; first-preference sizes give
  plurality veto. Everything between is a rule too: a dial from protecting minorities to resisting clones.
* **Which average?** The power mean of utilities runs from the total (p = 1) through Nash (p → 0) to the worst off
  (p → −∞). One cardinal count replaces three.
* **Weight as a small machine.** Storable votes, karma, perpetual voting, reputation and vote decay are all
  `next weight = f(weight, what I spent, whether I won)`. One slot taking `f` replaces a growing list, as `COUNTERS` does for counts.
* **Mechanisms made of mechanisms.** *Then* (a shortlist, then a choice), *or* (a lottery between two), *unless* (a veto by a
  second body) and *per decision*. `senate`, STAR and `by_lot` are special cases, each wired in by hand.
* **Who, how many, how often.** `jury`, `panel`, `dictator` and `all` differ in three numbers: how many hold office, how they
  are spread over groups, and for how long. Jury size can then grow with N, and `sortition_sqrt` in [`polity-lab`](https://github.com/act65/polity-lab) shows that this matters.

## 4. Neighbours

[pref_voting](https://pypi.org/project/pref-voting/) ○ has many more counting rules and axiom checkers: use it as an oracle, not a
rival. [Modular Politics](https://arxiv.org/abs/2005.13701) ○ makes the case for composable governance online.
`polity` differs in covering who votes, with what weight, at what price and over how many rounds, and in being fast enough to simulate at scale.
