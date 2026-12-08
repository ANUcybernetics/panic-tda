# What this repo is for

A map from the code and the backlog to the scientific question, written
2026-09-04 after a long run of instrument work had branched in several
directions at once, and redrawn 2026-10-04 once TASK-90's panel was in. If a
task is not on this map it is probably not worth doing.

## The question

What happens to meaning when it is passed repeatedly through a closed loop of
generative models? A text-to-image model draws a caption; an image-to-text model
describes the drawing; the description is drawn again. The weights are frozen,
so the loop is a fixed map and this is an _inference-time_ dynamical system ---
explicitly not training-time model collapse, which is a different mechanism with
superficially similar phenomenology.

The text-to-image step is stochastic (a fresh diffusion seed per invocation), so
the loop is a **Markov chain on captions**, not a deterministic map, and "fixed
point" is the wrong word for it. The vocabulary that usually comes with a
Markov chain (a stationary distribution, metastable regions, escape times) is
not the one the data supports. The panel is described in plainer terms. A
caption's embedding is where its prompt sits in this network, plus the run's
own offset from there, plus jitter that the next step does not keep. Each part
has a size and a persistence, and all of them are read off distances between
embeddings (`drift-and-memory.md`). In standard terms it is a nested
variance-components model: memory is an intraclass correlation and displacement
a variogram (`glossary.md`, "Distance statistics").

The captioner adds no randomness of its own: all five decode greedily
(decision-02), so the chain is a deterministic captioner composed with a
stochastic generator. Three of the five shipped a sampling config whose noise
alone was worth as much as the generator's, which would have made step-level
motion partly the captioner resampling its own prose; forcing greedy costs
nothing measurable in caption quality and makes RQ2's captioner effect a
statement about descriptive style rather than about each vendor's shipped
temperature.

Two research questions:

- **RQ1, memory and movement.** Does a run forget its prompt, how fast, and
  does it settle? Hintze et al. (Patterns 2025) report convergence on generic
  motifs, but define attractors by k-means on _endpoint_ embeddings at t=100
  --- which assumes convergence rather than demonstrating it. The
  trajectory-based test is direct: whether runs from different prompts approach
  each other, and whether the two runs of one prompt stay closer than
  strangers.
- **RQ2, attribution.** They find the captioner explains 13.6% of drift variance
  against the generator's 0.2%. Which half of the loop sets what in a
  current-generation panel? There are two answers to give. One is for where a
  caption ends up: how far it moves when the generator, the captioner or the
  prompt is swapped. The other is for how it moves: the jitter in a step, what a
  step keeps, and memory. The Hintze-matched decomposition over step-to-step
  drift is reported as one comparability table, since that response is mostly
  jitter (TASK-89, TASK-103). With four levels per factor either answer
  describes this panel rather than the model class.

## Where the science is written

`~/projects/research-papers/typst/semantic-dynamics-2026/` --- `body.typ` is a
structural skeleton with per-section notes, intended claims, and DECISION
markers for open design choices. **That file is the plan.** This repo is the
instrument and the data, and the paper follows the repo. Its research questions
and section notes are this map's.

The superseded SMC 2025 version is `typst/semantic-topologies-2025`.

## What the data says

### The panel: prompt, offset and jitter

TASK-90's panel is 16 networks, 20 prompts, two runs per prompt and 150 text
states per run, and `panel-audit.md` is the check that its data is sound.
TASK-103 reads it off distances between embeddings, with no clustering.
`drift-and-memory.md` has the tables and figures.

- Four-fifths or more of the distance between consecutive captions is jitter
  that the next step takes back, in every network.
- A run's own offset is the largest part. The two runs of a prompt are 0.36
  apart by the end, jitter removed, and have nearly stopped separating.
- The prompt still fixes a third of where a run sits. Memory, the prompt's
  share, falls from 0.71 to 0.35 and has almost stopped falling. It is 0.64 for
  a red apple and 0.12 for a city turning into a forest.
- Runs from different prompts do not converge. The distance between them falls
  4% over a run, and the fall is distinguishable from none only in networks
  with Flux2Dev or JoyCaption.
- Within a run, displacement is still growing at the longest separation the run
  allows, and is 23--59% of the way to the distance between twins.
- The captioner sets the jitter and the generator sets how much of a step is
  kept. For where a caption ends up, swapping either moves it 0.07 once the
  captioner's way of writing is removed, against 0.19 for swapping the prompt.
- Seven of the 640 runs spend a third or more of their length on images with
  almost nothing in them, and four end there.

### The long follow-up: memory falls slowly, and no run covers its region

TASK-104 ran six of the panel's networks to 1,000 text states, five prompts by
eight runs (experiment `01a10613`, `follow-up-audit.md`). TASK-105 read it the
same way (`drift-and-memory.md`, "What the long follow-up shows").

- No prompt is forgotten. Averaged over the six networks memory is 0.39 at
  state 150 and 0.25 (0.21--0.30) at 1,000, still falling by about 0.05 per
  doubling of the run's length. It ends between 0.12 and 0.44 by network.
- In two Gemma4 networks twins are still separating and memory is still
  falling. In the other four twins have stopped separating as far as the data
  can tell, and memory falls only as strangers converge. A level cannot be told
  from a slow fall in any of the six.
- A few runs from different prompts arrive at a common place, and most stay
  unrelated. The stranger distance falls 5--8% in four of six networks under
  Qwen3Embed and by over 3% in one under BGE-M3. A model judge scores 8% of
  pairs of runs of different prompts as sharing a subject or a setting at the
  end, against under 1% at the start (`checks-on-the-distances.md`).
- A run has not covered its prompt's region in 500 states: 42--65% of the way
  at a separation of 500, and still climbing. On the course of its own curve
  it would get to 90% at 1,800--11,000 states.
- A prompt's centre moves early and is still from state 400 on. In 12 of 30
  prompt-and-network pairs the eight runs do not share one region. Most of
  those are a core of several runs at one place, such as a spiral galaxy, a
  grid of apples or a flat yellow field, with the rest spread as widely as any.
- At 150 text states the follow-up agrees with the panel on memory, offset and
  displacement in every network. Step size disagrees in one Moondream3
  network, unexplained.

### Checks on the description, and a first pass at a model

Seven cheap analyses of December 2026, each with its JSON beside the script.

- **A second embedder agrees.** Under BGE-M3 memory falls, jitter is most of a
  step, and displacement is slow and ages, in every network of both
  experiments. The two embedders rank networks and prompts alike (Spearman
  0.93 and 0.97 for memory at the end). They agree only moderately on single
  pairs of captions (0.64), and disagree on whether prompts end closer
  together: 16 of 16 panel networks against 5 (`embedder_robustness.py`).
- **A judge who reads the captions agrees with the embedders.** A language
  model scored 556 pairs blind for how alike the scenes are. Both embedders
  rank its scores at Spearman 0.92--0.97 within a captioner. People have yet
  to score the 60 pairs set aside for them (`judged_similarity.py`).
- **The image side moves the same way.** Compressed image size is subdiffusive
  and ages, and ranks the six follow-up networks as the captions do (0.94 for
  the ageing exponent). It does not confirm how much of a prompt is remembered
  (`image_side.py`).
- **Runs are confined, and stationary models fail.** From state 150 over the
  next 800, a run moves 0.20--0.36 while the distance to its twin grows
  0.01--0.12. Late in a run it sits within two jitters of where it was fifty
  states earlier 33--75% of the time, against 1--17% near the start. One or
  two timescales, or a power law, fitted to the panel overpredict the
  follow-up's movement by 1.1--3.8 times. A confined walk with lengthening
  waits is the candidate left (`minimal_model.py`, TASK-117).
- **Jitter does not need a new seed.** With one seed held at every step the
  loop is a deterministic map, and it keeps about four-fifths of its jitter.
  One run of six reaches a cycle in 150 states. Measured on one network so
  far (`fixed_seed_check.py`).
- **Twin distance is mostly the single pair.** At the end of a run it splits
  10% prompt, 7% network, 13% prompt-on-network and 70% the pair itself, which
  sizes any test of what about a prompt predicts memory (`prompt_pilot.py`).
- **Words fade and a style arrives.** Prompt words survive 0.14--0.50 at state
  149 and 0.04--0.35 at 999. The words that gain are colours and intensity
  words, particular to the captioner (`caption_words.py`).

<!-- TODO(write-up): update the fixed-seed figures from `analysis/fixed_seed_check.json` once the Moondream3 passes are in -->

### The Markov state model had nothing to count

A Markov state model estimates escape times from runs crossing between states
they share. In every cell of the panel each run keeps to its own region. A
partition coarse enough for runs to share states is one they almost never
leave, and one fine enough to be crossed gives states private to a single run
(`analysis/trajectory_mixing.py`). TASK-76 carries the rationale and is
archived.

### The step settles before the run does

`analysis/long_horizon_baseline.py` reads the four 200-step experiments from
February and March (old lineup, truncated captions, Moondream in `short` mode;
design evidence, not paper data). Median step-to-step distance falls from
roughly 0.051--0.082 to 0.030--0.050 and stays there, and distance from the
initial caption stops growing in the same window. That was read as a stationary
regime.

The panel agrees about the step and corrects the reading. Its step size changes
little after the first 25 text states (0.046 falling to 0.041). Two states of
one run still get further apart with separation, as far as a 150-state run can
show, and movement keeps slowing as a run ages. A steady step is what jitter
looks like, and says little about whether the slow part has settled.

Every number from the old runs was recomputed on 2026-09-05 after TASK-96 found
the stored vectors had been mean-pooled; the distances are about three times
larger on the corrected scale, and the plateau keeps its shape.

### Exact caption repetition is not absorption

In the 200-step runs, a run whose caption repeats on consecutive steps leaves
that string immediately: afterwards about 2% of steps sit at it, no run ever
stays, and around fifty distinct strings follow. Repetition tracks caption
length and nothing else --- 38 of 40 runs for a 23-word captioner, 0 of 32 for a
100-word one. Under random seeds a repeat is a coincidence of a low-entropy
captioner. In the panel, where decision-01 has made every captioner three to
seven times more verbose, repeats are 1.5% of late steps or less in thirteen
networks. The other three, at 3--9%, all use Moondream3, the shortest
captioner. Repetition is a descriptive statistic, not a state definition.

### A run covers its region, given long enough

The 5,000-invocation runs of April 2025 are the only data deep enough to see
where displacement goes (`analysis/long_run_drift.py`; old models, short
captions, two prompts with no content). In all four networks a run's
displacement climbs to the distance between independent runs. One network is
there within 200 text states, and two are still short of it at 1,250. One,
SDXLTurbo + BLIP2, also converges: the distance between its runs falls from
0.82 to 0.61 over 2,500 text states.

The long follow-up, with prompts that have content, is slower. In no network
has a run covered its region by a separation of 500 states.

### EVoC's outliers are not sparse space, and outlier time is not transit time

TASK-75 (`backlog/docs/outlier-sparsity.md`) measured the reading the
programme had assumed. Outliers have the same local density as clustered
points; the 26--45% outlier share holds across every EVoC hyperparameter but
the outlier set changes wholesale under it, and a second EVoC pass over the
outliers alone leaves 39% of them unlabelled again, so the share is the
procedure's, not the data's. Length and captioner explain nothing. Three
quarters of outlier time is runs that end in the outlier region or never leave
it (median 19-step tails); genuine transits between clusters are a tenth. The
outlier region is one connected, ordinarily dense place that thousands of runs
settle into and EVoC does not partition. Consequence: no analysis rests on
EVoC's labels.

## What the literature adds

A 2026-09-04 search (four angles: closed-loop genAI, MSM methodology, iterated
learning and other analogues, drift/noise measurement) changed three things and
confirmed the rest. Citations are in the paper skeleton's Related work notes.

- **Many short runs were the right design, for a different reason.** The
  longest resolvable implied timescale scales with aggregate sampling time, not
  single-trajectory length (Sinitskiy & Pande 2018), and the uniform factorial
  was built on that. The argument needs runs that visit common states, and the
  panel's do not. What two runs per prompt across a full factorial did buy is
  the twin. With it, a run's own offset and its prompt's share can be told
  apart. A few long runs would have had no twins.
- **Iterated learning says what forgetting would look like.** A chain of
  samplers converges to the learner's prior regardless of where it started
  (Griffiths & Kalish 2007). Prompt memory measures "regardless of where it
  started" directly, and at 1,000 text states the follow-up's chains are not
  there: memory is 0.25 and falling slowly. "Whose prior does the chain
  sample from?" (TASK-91, archived) asks about a stationary distribution the
  panel does not reach; a restated test would be a new task.
- **Distance from origin and step size each mislead alone.** Conde et al. track
  distance from origin, which keeps growing under a stationary chain on a large
  state space. Step-to-step distance plateaus early, and Vats, Crandall & Goree
  (2026) report the same local-before-cumulative pattern, but a step is
  four-fifths jitter and says little about the slow part. The curve to
  report is displacement against separation, with the jitter removed.
- **A text-only loop collapses, by its authors' measure.** Kong et al.
  (arXiv:2605.17193, 2026) run three LLM agents for up to 1,000 rounds with
  frozen weights. They report semantic collapse that thirteen interventions do
  not undo, and they separate it from training-time model collapse as this map
  does. Their measure, distance from a run's own start, cannot tell collapse
  from memory, and their runs share one start. The follow-up's twins and
  strangers show memory and little convergence. Whether the image step is the
  difference is open (`kong-2026-semantic-collapse.md`).

- **TASK-89 has a decision rule and a caveat.** Drift is called real only above
  the Bland--Altman minimal detectable change computed from the seed-resample
  spread, and distilled generators may be the _least_ seed-noisy (distillation
  flattens seed sensitivity), so the noise share is measured per model with no
  assumed direction. In the panel the jitter differs more by captioner than by
  generator. Padding is a perturbation in T2I text encoders (Toker et
  al. 2025), which is why `max_sequence_length` is frozen.

Also worth carrying: an AR(1) fit to the embedding trajectory (Xu &
Griffiths 2010) gives a clustering-free attractor-strength statistic, of which
TASK-103's jitter estimate is a two-lag relative, and compression pressure under
a transmission bottleneck (Kirby et al. 2015) is the mechanism behind short
captions repeating and long ones not.

## The horizon

The paper does not claim a fixed 1000-iteration horizon. The panel ran 300
invocations, which is 150 text states, and that settles some things and leaves
others open. It is long enough to see the jitter, the early movement that twins
share, the twins separating, and memory falling to a level. It is too short to
see whether memory stays at that level. At the rate of the last fifty states
the twins would reach the stranger distance after about another 570 text
states, and that rate has been falling. It is also too short to see a run cover
its prompt's region, which the old runs say takes from 200 to more than 1,250
text states.

So the next experiment was fewer prompts, more runs per prompt and a longer
run. TASK-104 ran it as experiment `01a10613`: five prompts by eight runs in
six cells, to 1,000 text states, for 20 GPU-days (`long-follow-up-design.md`).
At 1,000 text states memory is still falling, too slowly to tell from a level,
and runs have not covered their regions. Either question would need runs of
several thousand text states. TASK-105 projects 1,800--11,000 for a run to
cover its region. The panel's own step times priced it. A cell of
40 runs to 1,000 text states costs two to four days with Flux2Klein, SD35Medium
or ZImageTurbo. With Flux2Dev it costs 21 to 27, which is why Flux2Dev is not
in it.

Measured per-item times (the model predicted 14.9 days for the earlier July
panel, which took ~17; the 4x4 panel's own time is given below):

<!-- TODO(write-up): recheck both run times: 14.9 predicted and ~17 taken for the July panel (`long-horizon-design.md`), 19.5 days for the 4x4 panel (first run inserted 2026-09-14, last invocation 2026-10-03) -->

| scenario                                | GPU-days |
| --------------------------------------- | -------- |
| a 50-step 4x5 panel, 20 prompts, 4 runs | 9.8      |
| 250 steps, full 4x5, 20 prompts, 4 runs | 48       |
| 300 steps, full 4x5, 20 prompts, 4 runs | 58       |
| 300 steps, full 4x5, 20 prompts, 2 runs | 29       |

The panel is 4x4, not 5x5. GLMImage was removed (TASK-94): dropping it takes the
300-step four-run design from 89 GPU-days to 58, which is what made the horizon
affordable at all, and leaves Flux2Dev at 78% of all text-to-image time. Qwen3VL
was removed (TASK-101): its captions of early-step images exceed the 512-token
encoder ceiling, and so do its smaller variants'. TASK-90 settled on two runs
per prompt, and the 4x4 panel took 19.5 days of wall clock against the 20
GPU-days estimated (`backlog/docs/long-horizon-design.md`).

## What each task is for

| task                              | kind                    | serves                                                          |
| --------------------------------- | ----------------------- | --------------------------------------------------------------- |
| TASK-90                           | closed                  | the dataset both RQs need: 640 runs of 300 invocations          |
| TASK-103 jitter, offset, memory   | **primary description** | Results I, and both RQs as now stated                           |
| TASK-104 the long follow-up       | closed                  | six networks, five prompts by eight runs, 1,000 text states     |
| TASK-105 reading the follow-up    | **primary description** | memory falls slowly; no prompt forgotten, no region covered     |
| TASK-76 Markov state model        | abandoned               | the panel has no states that runs both share and cross          |
| TASK-89 drift/noise decomposition | closed                  | the noise floor is most of the step; Null models, and RQ2       |
| TASK-75 outliers as sparse space  | closed                  | failed: outliers are not sparse, transit time is not observable |
| TASK-77 TDA keep/kill             | closed                  | killed: no Results III; methods paragraph, distance stats kept  |
| TASK-91 prior-matching test       | archived                | presumes a stationary distribution the panel does not reach     |
| TASK-100 encoder truncation       | methods                 | share of captions cut at 512 tokens; measured, reporting open   |
| TASK-88 new model candidates      | archived                | captioner settled in TASK-87; embedders never screened          |
| TASK-92 captioner decoding        | closed                  | why the captioner contributes no noise (decision-02)            |
| TASK-93 seed recording            | closed                  | attributable within-condition variation; RQ2 rests on it        |
| TASK-94 GLMImage removed          | closed                  | why the text-to-image side is four                              |
| TASK-101 Qwen3VL replacement      | closed                  | why the captioner side is four: the 512-token ceiling           |
| TASK-117 a model of the curves    | open, first             | stationary forms fail; a confined waiting model is next to fit  |
| TASK-116 content of the captions  | open, pilots done       | where runs go, set against Hintze's motifs; a sample is next    |
| TASK-118 embedder and judgement   | open, people's scores   | holds under BGE-M3 and a model judge, but for convergence       |
| TASK-112, 113 seed and length     | open, after 117         | a fixed seed does not quiet the loop; the seed arm is restated  |
| TASK-114, 115 predictors          | open                    | what about a prompt predicts how much is kept over 150 states   |
| TASK-111 text-only and history    | deferred                | the arms that move toward Kong et al.'s design                  |

Dependency order for the analysis tasks is **89 → 75 → 103 → (77)**. TASK-89
came first because it decides how much of each step is deterministic drift and
how much is generator sampling noise. On the old 200-step runs it found the
generator's own sampling accounts for essentially the whole settled step
(89--107% of it, matched by generator), falling to 53--62% in the 50-step arms
where the chain is still drifting. TASK-103 re-measured that on the panel's own
trajectories: about four-fifths of a step by the chain's own estimate, and
nine-tenths by redrawing 528 steps at new seeds. TASK-75 answered negatively: the
outlier share is an artefact of the clustering procedure and outlier time is
settled time. TASK-76 was to be the standard MSM pipeline, and was abandoned
when the panel turned out to have nothing for it to count. TASK-103 replaced it
with a description that needs no states. TASK-77, measured against that, killed
persistent homology: the diagrams add nothing to distance statistics, and the
sliding-window loops on 1,000-state runs are rewordings of one settled caption
(`tda-keep-kill.md`). TASK-92 and TASK-93 gated TASK-90 rather than the analysis chain: both
change what a recorded step means, and neither can be applied to a run after
the fact.

The open tasks ask why the loop does what the description says. TASK-117 and
TASK-116 run first, on data already held, with TASK-118 beside them. TASK-113's
arms wait on TASK-117, whose model says before any GPU time what each arm
should show (`analysis/follow_up_premises.py` is the check that a single
timescale does not fit).

## What is instrument, and why it took so long

Everything closed in the 2026-09-02/04 stretch was making the instrument
trustworthy rather than answering the question. It is recorded because the
results matter, but none of it is a paper claim:

- caption truncation was silently cutting four of five captioners
  (TASK-80/82/85, decision-01) --- and it changed the dynamics, not just the
  captions: step-to-step distance fell 13% once captions were complete
- diffusion step counts were never measured against a quality metric (TASK-83);
  Flux2Dev went 15 to 12 steps
- models floated to whatever was cached; all are now pinned (TASK-84)
- the captioner lineup was two generations old (TASK-87)
- batching headroom (TASK-74/78), step-level CUDA retry (TASK-79)
- NomicVision silently wrote zero vectors (TASK-86); image embedding is now
  removed, since every second state in an alternating network is
  already text
- FTLE removed (TASK-73): bounded distances on the unit sphere mean the
  fits never worked

The instrument was in a known state for the long-horizon run. The audit after
it (`panel-audit.md`) regenerated stored images, captions and embeddings from
their stored inputs. It found nothing in the panel that was not the loop's own
doing.

## Standing constraints

- **Three rules for using the literature.** The trajectory-mapping and
  metastability work (MSM, milestoning, iterated learning, serial reproduction)
  is old, stable and the thing to build on. Results about generative models
  themselves date fast: cite them as context, never as a foundation, and
  re-verify any that a design choice would rest on. Hintze et al.
  (Patterns 2025) is the motivating paper: every result should read as a direct
  answer to something they claimed or left open, and the goal is clear,
  interesting results rather than coverage.
- **Captioners decode greedily.** The diffusion seed is the loop's only source
  of randomness (decision-02). `set_i2t_greedy/1` exists so the analysis
  scripts can measure the shipped sampling configs; nothing that writes to the
  database uses it.
- **Seeds are random and must be recorded.** Fixing the seed would turn the
  chain into one seed's deterministic map and change what RQ1 means, so every
  text-to-image invocation draws its own. Storing it is what makes
  within-condition variation attributable and any step regenerable. A run
  cannot be given seeds afterwards, which is why this landed before TASK-90
  (TASK-93).
- **At least two runs per prompt, in every network.** The twin is what
  separates a run's own offset from where its prompt sits, and everything in
  TASK-103 that is not jitter rests on it. More runs per prompt would give each
  prompt's centre directly.
- **Nothing in the primary analysis is clustered.** `mix cluster.recompute` is
  destructive and global: it relabels every experiment. If a figure ever needs
  EVoC labels, collect all the data, cluster once, and make every such figure
  from that clustering.
- **`max_sequence_length` is not a neutral knob.** It sets padding length and
  perturbs generation even with identical text, so fix it before a run.
- **512 tokens is the binding caption constraint**, not generation length ---
  SD35Medium hard-caps there. It is a constraint on which captioners are
  eligible, not a parameter to tune. In the panel 0.36% of captions ran past
  it, nearly all Gemma4's (TASK-100).
- **Validate every new model before committing GPU time.** Four separate traps
  in TASK-87 were invisible in model output and would each have failed hours or
  days into a run.
