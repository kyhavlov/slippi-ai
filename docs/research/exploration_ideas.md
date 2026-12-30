I think this is probably the most interesting remaining research problem for the project. And I think there are some genuinely promising approaches that would represent a substantial departure from how we're currently doing RL.

I've spent some time looking through the literature, including research on competitive multi-agent games, hierarchical RL, exploration using demonstrations, and automated curriculum generation. I've also reviewed our existing scenario infrastructure and some of our historical coordination experiments.

**My strongest intuition is that we're exploring at the wrong level of abstraction, and spending most of our exploration budget in the wrong places.** I'd try to address both of those problems together.

There are five areas of research I find particularly promising.

---

# 1. Explore intentions instead of controller inputs

This is probably the biggest potential breakthrough in my opinion.

Consider discovering an Armada shine. Our current policy has to produce something resembling:

- Run toward the ledge.
- Jump offstage.
- Continue drifting away from safety.
- Adjust positioning toward the opponent.
- Time a shine.
- Recover afterward.

Even if the individual actions are all relatively probable, the probability of discovering the entire sequence can be extremely low. And increasing entropy or reducing KL doesn't necessarily help much, because it also decreases the consistency of execution.

What we'd really like the model to explore is something closer to:

> What if I committed to intercepting that opponent deep offstage?

And then have its existing mechanical competence handle the details of executing that idea.

There's a substantial body of research on exactly this general problem, called **hierarchical reinforcement learning and skill discovery**.

Some particularly relevant papers:

- [Learning Latent Plans from Play](https://arxiv.org/abs/1903.01973) — learns a representation of distinct skills from unstructured human gameplay-like demonstrations, without manually labeling the individual skills.
- [SPiRL — Accelerating Reinforcement Learning with Learned Skill Priors](https://arxiv.org/abs/2010.11944) — learns both a space of skills and a distribution over which skills are appropriate in a given situation.
- [Skill-Critic](https://arxiv.org/abs/2306.08388) — allows RL to improve both the selection and execution of previously learned skills, including an experiment in Gran Turismo Sport.
- [DeepMind's humanoid football research](https://arxiv.org/abs/2105.12196) — builds from human motion imitation through intermediate skills to competitive gameplay, with emergent passing and division of responsibilities.

### How I imagine applying this to our project

We already have an enormous dataset of sequences of good Melee gameplay. We could use it to learn a compressed representation of what a player is trying to accomplish over, say, 30–60 frames.

Conceptually:

```text
During pretraining

Current state + next 48 frames of demonstrated gameplay
                         │
                         ▼
                   Plan encoder
                         │
                         ▼
                  Latent skill z
                         │
                         ▼
Current observations ──► Policy ──► Controller inputs
```

The plan encoder gets to see what the player actually did. The policy learns to reproduce that behavior when conditioned on the resulting representation.

We separately train a model to predict plausible plans from the current observable situation.

```text
During RL

Current observations ──► Plan selector
                              │
                              ▼
                         Latent skill z
                              │
                              ▼
Current observations ──────► Policy ──► Controller inputs
```

The latent skill could persist for several of our six-frame inference steps. Crucially, the underlying policy still observes the game and adjusts its execution throughout that period.

We could also let it abandon a plan when interrupted.

The hope is that the model automatically develops representations corresponding to things like:

- Approaching from above.
- Retreating while covering an escape route.
- Intercepting a recovery.
- Waiting for a teammate's throw.
- Pursuing a high opponent.
- Maintaining projectile pressure.

We wouldn't tell it what any of those things are called or explicitly enumerate them. Those would ideally emerge from compressing and reconstructing human gameplay.

### Why this could be so valuable

RL could now explore combinations of existing mechanical capabilities at a much higher level.

Even if no human replay demonstrated the exact strategy we want, the constituent skills might already exist.

The major risk here is that the learned latent space ends up encoding irrelevant information, opponent behavior, or essentially just compressed controller inputs. We'd need to verify that manipulating the latent actually produces coherent, controllable changes in gameplay.

I'd also want to preserve the ability to improve the underlying policy through RL. Otherwise, we risk permanently constraining ourselves to human mechanics.

---

# 2. Coordinated exploration through shared latent variables

This is the research area I think is most directly applicable to your Peach/Sheik example.

There's a paper called [MAVEN — Multi-Agent Variational Exploration](https://arxiv.org/abs/1910.07483), published at NeurIPS, that addresses a very similar problem in StarCraft.

The underlying issue is that coordinated strategies can be effectively undiscoverable when each agent explores independently.

Imagine the following hypothetical payoff table:

| | Peach approaches normally | Peach floats above needle height |
|---|---:|---:|
| Sheik approaches normally | +1 | −1 |
| Sheik fires grounded needles | −1 | **+5** |

If Peach almost never floats in the appropriate position, Sheik learns that firing needles is generally a poor decision.

If Sheik almost never fires needles, Peach learns that floating in that particular position is generally a poor decision.

Both agents can independently learn to avoid the components of the strongest joint strategy.

This is related to a known multi-agent learning problem called **relative overgeneralization**.

MAVEN introduces a shared latent variable that coordinates the exploratory behavior of teammates. It encourages the learned modes to produce distinct joint trajectories.

The paper uses an episode-level variable and a different learning algorithm from ours, but I think the underlying principle is extremely relevant.

### What I'd try

Expanding on the previous section, imagine learning a representation of **both teammates' actions together**.

```text
                   Team plan
                   /       \
                  /         \
          Sheik's role     Peach's role
                │               │
                ▼               ▼
           Sheik policy     Peach policy
```

The team could sample a joint plan, with each player receiving their own role within it.

This makes coordinated exploration dramatically easier in principle. It can turn two individually unlikely decisions into a single unlikely team decision.

There's also a related paper, [Hierarchical Cooperative Multi-Agent Reinforcement Learning with Skill Discovery](https://arxiv.org/abs/1912.03558), which demonstrated agents learning complementary skills without manually specifying rewards for each individual skill.

### The important caveat for us

We'd need to decide whether explicit shared coordination is something we're comfortable allowing during actual gameplay.

My preference initially would be to use it **as a training-only exploration mechanism**.

We could generate successful coordinated gameplay using shared plans, then teach our ordinary independent policies to recognize and reproduce those situations through observable game information.

That distinction matters. If a strategy requires knowledge of a teammate's private intentions that couldn't reasonably be inferred, we shouldn't expect it to transfer perfectly.

There's an interesting precedent for separating these roles in [SkillS — Adaptive Skill Sequencing for Efficient Temporally-Extended Exploration](https://arxiv.org/abs/2211.13743). They use existing skills to improve exploration while allowing the final policy to learn independently from the resulting experience.

---

# 3. Competitive Go-Explore actually exists

I think you're correct about the limitations of directly applying Go-Explore, but I found a paper that addresses almost exactly your objection.

[Accelerate Multi-Agent Reinforcement Learning in Zero-Sum Games with Subgame Curriculum Learning](https://arxiv.org/abs/2310.04796), published at AAAI 2024.

Their algorithm is called **Subgame Automatic Curriculum Learning (SACL)**.

They tested it in competitive multi-agent environments including Google Research Football and OpenAI's hide-and-seek environment.

The basic idea is:

1. Play ordinary games.
2. Maintain an archive of encountered game states.
3. Estimate which states are particularly useful to learn from.
4. Frequently restart competitive play from those states.
5. Continuously update the archive and the sampling priorities.

They prioritize states using a combination of changes in estimated value over training and uncertainty in those estimates.

In hide-and-seek, they achieved all four stages of emergent strategic behavior using approximately half the samples required by their self-play MAPPO baseline.

There's also an older paper called [Backplay](https://arxiv.org/abs/1807.06919) that demonstrated the effectiveness of moving starting positions progressively backward through demonstrations, including in a four-player competitive game.

### Why this is especially attractive for us

We've already built much of the necessary infrastructure.

MSL supports exact state copying, saving, restoring and rollback. Our replay-practice infrastructure already handles controller history, observation history, recurrent warmup and delayed action alignment.

We could generalize that infrastructure to automatically capture interesting states from ongoing self-play.

For example, suppose an ordinary game generates a position where:

- Fox is near ledge.
- Falco is recovering from deep offstage.
- Most continuations result in Falco recovering.
- Occasionally Fox manages something substantially better.

We could replay that position hundreds of times, with both players making fresh decisions, and let RL work out what to do.

Then we could move the starting position progressively earlier to learn how to create the opportunity in the first place.

There's no requirement that the state have a guaranteed winning continuation. We're interested in improving the **expected outcome against a distribution of opponent responses**.

### How to choose interesting states automatically

I'd experiment with several signals:

| Signal | What it might identify |
|---|---|
| Critic disagreement | Poorly understood situations |
| Rapidly changing state value | Situations where the model is actively learning something |
| Large variation in outcomes between continuations | Potentially consequential decisions |
| Unusually successful low-probability behavior | Promising discoveries |
| Novel combinations of player positions and interactions | Underexplored situations |
| Strong dependence on teammate behavior | Coordination opportunities |

We'd have to distinguish genuine opportunities from situations whose outcomes are simply noisy or entirely controlled by the opponent.

Which brings me to what might be my favorite idea here.

---

# 4. Counterfactual exploration using MSL's rollback capabilities

**This is the approach I'd investigate first in practice.**

It's inspired by several different research directions, particularly [influence-based multi-agent exploration](https://arxiv.org/abs/1910.05512) and [search over enormous action spaces in Diplomacy](https://arxiv.org/abs/2110.02924).

It's also something we're unusually well equipped to do because of MSL.

Imagine periodically capturing a state during self-play and branching it into multiple continuations.

```text
                    Original state
                          │
       ┌──────────┬───────┴───────┬──────────┐
       ▼          ▼               ▼          ▼
    Normal    A explores      B explores    Both explore
    play
```

We evaluate the branches over the following few seconds, with the opponents continuing to respond naturally.

Initially, the exploratory decisions could come from other plausible actions sampled from the existing policy, alternative specialist policies, or short action sequences retrieved from similar replay situations.

Eventually, they could come from the higher-level learned plans described earlier.

### Detecting coordination automatically

Suppose we find a particularly successful joint continuation. We can then perform a controlled experiment.

| Branch | Expected return |
|---|---:|
| Both players follow their ordinary policies | 0.12 |
| Only player A tries the alternative | 0.08 |
| Only player B tries the alternative | 0.10 |
| Both players try their alternatives | 0.42 |

We can calculate an interaction effect:

\[
I = V(A',B')-V(A',B)-V(A,B')+V(A,B)
\]

In this example:

\[
I = 0.42-0.08-0.10+0.12=0.36
\]

We've identified a potentially valuable coordinated strategy whose constituent actions are individually undesirable.

We didn't need to understand anything about needles, floating, or any specific technique to identify it.

We'd still require positive absolute improvement, and we'd validate it across fresh opponent responses. A high interaction effect alone isn't sufficient.

I think this could become a remarkably powerful **automatic coordination discovery mechanism**.

### Making it computationally feasible

We don't need to search every state, or even close to every state.

A hypothetical pilot might look like:

- 512 captured starting positions.
- Eight candidate continuations per position.
- Four opponent-response samples each.
- 180 physical frames per continuation.
- Re-evaluate the strongest two candidates and baseline with twelve fresh response samples.

That's approximately **25 million total player-frames** including the second evaluation pass.

Our recent V64 run achieved around 183k live player-frames/sec during RL. At that throughput, the arithmetic works out to just over two minutes of equivalent processing. Actual wall time would include additional branching, state management, batching and evaluation overhead, which we'd have to benchmark.

Still, this is very much within our computational domain.

We could progressively allocate more compute to promising branches and abandon inferior ones early. Eventually we could train a small network to predict where branching is worthwhile, using the results of earlier searches as supervision.

### Handling the long-horizon problem

We could retain promising *intermediate* states and branch again from those.

For the Armada shine example:

1. Discover that leaving the stage sometimes produces better outcomes.
2. Explore variations of the offstage approach.
3. Discover positioning that makes interception possible.
4. Explore alternative attacks and timings.
5. Practice creating those positions from earlier starts.

The danger is prematurely pruning a counterintuitive intermediate state because our existing critic thinks it's bad. I'd reserve a portion of the search budget for structurally novel branches regardless of predicted value.

We'd also need to preserve the actual 18/6 information constraints throughout. Search can examine privileged simulator state for evaluation, but learned decisions must remain executable from legally available observations.

And search-selected trajectories shouldn't simply be inserted into on-policy PPO as though they were sampled normally. We'd want a separate imitation or policy-improvement objective, or use the discoveries to generate new on-policy practice opportunities.

---

# 5. Discover strategies through alternative objectives and competitive populations

Another approach I think deserves serious consideration is generalizing what we're already planning with the teammate-spacing specialist.

There's a paper called [Discovering Diverse Multi-Agent Strategic Behavior via Reward Randomization](https://arxiv.org/abs/2103.04564).

The authors found that ordinary multi-agent policy gradients repeatedly converged on particular suboptimal strategies. Training policies with randomized alternative reward functions allowed them to discover other effective strategies and then improve performance under the original objective.

DeepMind also did something related in its [Quake III Capture the Flag research](https://arxiv.org/abs/1807.01281), where agents learned internal reward functions and operated across multiple decision-making timescales.

### How I'd apply this

Instead of manually designing a specialist for every possible technique, define a relatively small vocabulary of generic gameplay properties:

- Distance to teammate.
- Distance between opponents.
- Stage control.
- Relative positioning.
- Simultaneous pressure on one opponent.
- Time opponents spend unable to act.
- Teammate freedom of movement.
- Risk tolerance.
- Offstage positioning.
- Projectile activity.
- Opponent isolation.
- Recovery resources consumed.

Then generate different mixtures of these objectives and train exploratory specialists.

Some will be terrible. Some may discover strategies we didn't anticipate.

We'd ultimately evaluate their discovered behavior under the ordinary competitive objective, and use successful ones as opponents, demonstration sources or starting points for further training.

The advantage here is that the amount of manual specification grows with the number of fundamental gameplay properties we care about, rather than with the number of techniques we want to discover.

### Accounting for RPS

There's another relevant research direction called [Policy-Space Response Oracles (PSRO)](https://arxiv.org/abs/1711.00832).

The general idea is to maintain a population of strategically distinct policies and train responses against mixtures of them.

We already have something of a foundation for this with the checkpoint league.

A strategy that loses against our current strongest policy might still be extremely effective against a particular class of opponents. Preserving it could force the main policy to learn defenses and adaptations that it would never encounter in ordinary self-play.

I'd particularly like to explore training specialists against **specific weaknesses identified in the population matchup matrix**, keeping specialists that introduce genuinely different matchup advantages.

That would give us a mechanism for continually generating new strategic problems to solve.

---

# What I'd actually build

I think there's a potentially very powerful combination of these methods.

```text
                 Ordinary self-play
                         │
                         ▼
            Capture interesting states
                         │
                         ▼
             Explore alternative plans
                         │
                         ▼
             Evaluate counterfactuals
                         │
                         ▼
          Validate against fresh opponents
                         │
                ┌────────┴────────┐
                ▼                 ▼
        Practice curriculum   Successful demos
                │                 │
                └────────┬────────┘
                         ▼
                  Improve policy
                         │
                         └─────► Repeat
```

I'd approach this incrementally.

| Priority | Experiment | Implementation effort | Potential upside |
|---|---|---|---|
| 1 | Automatic competitive state curriculum | Moderate | High |
| 2 | Counterfactual branching and discovery | Moderate–high | Very high |
| 3 | Reward-randomized specialists | Moderate | High |
| 4 | Learned individual skill representations | High | Very high |
| 5 | Joint team skill representations | High | Potentially transformative |
| 6 | Strategic population training | Moderate–high | High over the long term |

The first two could be developed largely independently of our existing model architecture.

## The first experiment I'd want to run

Before implementing any additional training mechanism, I'd take a strong v42 checkpoint and try to answer a few empirical questions:

- How frequently does the model already have substantially better continuations available if we sample multiple attempts?
- How often are those improvements reproducible against fresh opponent responses?
- How often does improving a continuation require both teammates to deviate from their normal behavior?
- How much additional improvement can we find by deliberately introducing coherent deviations from the model's usual choices?
- Can we predict which starting positions have the most potential for improvement without performing expensive search on all of them?

I'd use the existing Armada shine, team combo and target-switch scenarios as known examples to establish that the discovery mechanism works. Then I'd apply exactly the same mechanism to random, unlabeled doubles positions and inspect what it finds.

That last part would be particularly exciting. If it independently identifies opportunities for things like the Peach/Sheik coordination you described, without ever having been told to look for them, we'd have demonstrated something genuinely valuable.

---

## My overall take

I don't think there's an existing published algorithm that I'd confidently expect to plug into our project and solve this problem. The combination of input precision, reaction delay, competitive play, partial observability and teammate coordination makes it genuinely difficult.

But I think we have an unusually favorable starting position:

- A very strong pretrained policy.
- Millions of human demonstrations.
- A fast, deterministic simulator with exact state restoration.
- An extensive scenario and evaluation infrastructure.
- Multiple generations of competitively distinct policies.

Most research projects tackling exploration don't have all five of those available simultaneously.

**The direction I'm most excited about is using the simulator to automatically discover where better decisions are possible, and eventually learning a higher-level action space in which to search for those decisions.**

The former makes exploration computationally affordable. The latter makes it capable of finding things that ordinary policy sampling is astronomically unlikely to discover.

Together, I think they offer a credible path toward getting substantially beyond the human prior without requiring us to become experts in every undiscovered piece of Melee doubles strategy ourselves.
