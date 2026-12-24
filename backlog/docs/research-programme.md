# What this repo is for

A map from the code and the backlog to the scientific question. If a task is
not on this map it is probably not worth doing.

These notes state what is currently true. When an analysis is ruled out, its
finding and the reason go in its task, one line goes in "Ruled out" below, and
its note, script and JSON are deleted. Each figure belongs to one note and is
quoted from the JSON beside its script; other notes link to it.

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
markers for open design choices. **That file is the plan.** The
many-prompt study (TASK-114) is held for a later paper. This repo is the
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
- Both models affect the jitter, and how much of it is the captioner's depends
  on the embedder (43--75% on captions). The generator sets how much of a step
  is kept. In the analysis of variance of Hintze et al. the generator has 19--26%
  of step size on captions and the captioner 7--18%, against their 0.2% and 13.6%
  (`analysis/hintze_table.py`). For where a caption ends up, swapping either moves it 0.07 once the
  captioner's way of writing is removed, against 0.19 for swapping the prompt.
- Seven of the 640 runs spend a third or more of their length on images with
  almost nothing in them, and four end there.
- A caption repeats exactly on 1.5% of late steps or less in thirteen
  networks. The other three, at 3--9%, all use Moondream3, the shortest
  captioner. A run leaves a repeated caption again, so repetition is a
  descriptive statistic and not a state.

### The long follow-up: memory falls slowly, and no run covers its region

TASK-104 ran six of the panel's networks to 1,000 text states, five prompts by
eight runs (experiment `01a10613`, `follow-up-audit.md`). TASK-105 read it the
same way (`drift-and-memory.md`).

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

Each has its JSON beside the script.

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
  the ageing exponent) (`image_side.py`). Embedded directly, the images remember
  0.32 of a prompt at the end of the panel against the captions' 0.39, and rank
  networks (0.89) and prompts (0.97) alike (`image_robustness.py`).
- **Runs are confined.** From state 150 over the next 800, a run moves
  0.20--0.36 while the distance to its twin grows 0.01--0.12. Late in a run it
  sits within two jitters of where it was fifty states earlier 33--75% of the
  time, against 1--17% near the start (`minimal_model.py`).
- **A run waits and jumps.** A trap model with heavy-tailed waits, fitted to
  the panel's 150 states, predicts the follow-up's displacement to within
  0.74--1.23 and its slowing with age. Stationary models overpredict by
  1.3--2.0 times. The waits have no mean in 15 of 16 networks, and the
  captioner sets them more than the generator does (`waiting-model.md`).
- **Jitter is the captioner's response to small differences between images.**
  Re-encoding one image at another quality moves its caption by 0.8--1.0 of a
  jitter, and a new seed by 1.2--1.6 (`drift-and-memory.md`, "Where the
  jitter comes from").
- **With the seed held fixed, a Moondream3 run stops and a Gemma4 run does
  not.** The loop is then a deterministic map. All six Moondream3 runs are on
  a cycle within 26 states. With Gemma4, an arm of 40 fixed-seed runs keeps
  all of its jitter (0.99 of a fresh-seed baseline's, 0.92--1.06) and one run
  in 40 reaches a cycle in 150 states (`drift-and-memory.md`, "With the seed
  held fixed"; `ablation-arms.md`).
- **Caption length does not set the jitter or the waits.** Across captioners
  the longer writers have more jitter and longer waits. Gemma4 asked for
  captions a quarter as long keeps its jitter (1.04 of the baseline's,
  0.95--1.13) and its waits do not shorten. Its runs do start returning to
  captions they have already given, in 27 of 40 runs against none
  (`ablation-arms.md`, "With shorter captions").
- **Twin distance is mostly the single pair.** At the end of a run it splits
  10% prompt, 7% network, 13% prompt-on-network and 70% the pair itself, which
  sizes any test of what about a prompt predicts memory (`prompt_pilot.py`).
- **How typical a prompt is belongs to the network, and more to its captioner
  than its generator.** Typicality here is how near a prompt's first caption is
  to where the network's runs end. On it, two networks that share a captioner
  rank 1,055 candidate prompts at Spearman 0.59, two that share a generator at
  0.39, and two that share neither at 0.20. In the panel's 20 prompts it is
  tangled with concreteness (-0.51), and a set of 133 is built in which the two
  are crossed (-0.05) (`many-prompt-dataset.md`).
- **Objects fade about as fast as memory, and no ending is shared.** A
  quarter of a first caption's objects are left at state 149. What runs drift
  toward is particular to the network (sky and lightning, a galaxy, a plain
  background) and reaches about half the prompts at most. The gender a
  caption states does not shift. The annotator is not yet checked against
  people's labels (`caption-content.md`).

### Who decides: a shorter account of the same runs

Both experiments cross every generator, captioner and prompt, so the spread
between runs divides into the prompt's part, the models' and chance's
(`who-decides.md`).

- On images the prompt's share falls from 81% to 29% over the panel and chance's
  rises from 18% to 66%. At 1,000 states they are 19% and 72%.
- The odds of the prompt against chance fall by about a quarter each time a
  run's age doubles. Two numbers fitted to 150 states put memory at 1,000 within
  0.04.
- Neither model has more than 2% of the spread between the panel's images. But
  networks keep different parts of a prompt: what it does in every network falls
  to 5% by 1,000 states.
- Followed object by object, two runs of a prompt in one network lose mostly the
  same things (0.64 on a scale where 0 is independent losses) and runs in networks
  that share no model much less so (0.31).
- It says nothing of how a run moves. A trap model or a spread of lifetimes does
  that about equally well with three numbers shared by all networks.

### The old deep runs: a run covers its region, given long enough

The 5,000-invocation runs of April 2025 are the only data deep enough to see
where displacement goes (`analysis/long_run_drift.py`; old models, short
captions, two prompts with no content). In all four networks a run's
displacement climbs to the distance between independent runs. One network is
there within 200 text states, and two are still short of it at 1,250. One,
SDXLTurbo + BLIP2, also converges: the distance between its runs falls from
0.82 to 0.61 over 2,500 text states.

The long follow-up, with prompts that have content, is slower. In no network
has a run covered its region by a separation of 500 states.

### Ruled out

Each of these was tried and dropped. The task holds the finding and what it
rested on; the note and scripts were last present at the commit given.

| analysis                            | why it was dropped                                                                                                                                               | task              | last at   |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- | --------- |
| Markov state model, escape times    | each run keeps to its own region: a partition coarse enough for runs to share states is one they never leave, and a finer one gives states private to one run    | TASK-76, archived | `ca6d833` |
| EVoC outliers as sparse space       | outliers are as dense as clustered points, the outlier set changes wholesale with the hyperparameters, and three quarters of outlier time is runs that end there | TASK-75           | `ca6d833` |
| persistent homology                 | Rips diagrams are predicted by distance statistics; sliding-window loops at 1,000 states are rewordings of one settled caption                                   | TASK-77           | `ca6d833` |
| finite-time Lyapunov exponents      | distances on the unit sphere are bounded, and the fits never worked                                                                                              | TASK-73           | `ca6d833` |
| a stationary regime after a burn-in | step size is steady from state 25, but a steady step is jitter; twins keep separating and displacement keeps growing                                             | TASK-90, TASK-103 | `ca6d833` |
| noise share of a step, old runs     | measured on the 200-step runs of the old lineup; re-measured on the panel as jitter                                                                              | TASK-89           | `ca6d833` |
| whose prior the chain samples from  | presumes a stationary distribution the panel does not reach                                                                                                      | TASK-91, archived | none      |
| stationary models of a run's offset | one or two timescales, or a rate for each run, fitted to the panel overpredict the follow-up's displacement by 1.3--2.0 times and predict no slowing             | TASK-117          | live      |

No analysis rests on EVoC's cluster labels. `mix cluster.recompute` and
`mix experiment.diagrams` still exist and are run only on request.

## What the literature adds

Citations are in the paper skeleton's Related work notes.

- **Iterated learning says what forgetting would look like.** A chain of
  samplers converges to the learner's prior regardless of where it started
  (Griffiths & Kalish 2007). Prompt memory measures "regardless of where it
  started" directly, and at 1,000 text states the follow-up's chains are not
  there: memory is 0.25 and falling slowly.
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
- **Jitter has a decision rule and a caveat.** Drift is called real only above
  the Bland--Altman minimal detectable change computed from the seed-resample
  spread, and distilled generators may be the _least_ seed-noisy (distillation
  flattens seed sensitivity), so the noise share is measured per model with no
  assumed direction. In the panel the jitter differs by both captioner
  and generator. Padding is a perturbation in T2I text encoders (Toker et
  al. 2025), which is why `max_sequence_length` is frozen.

Also worth carrying: an AR(1) fit to the embedding trajectory (Xu &
Griffiths 2010) gives a clustering-free attractor-strength statistic, of which
TASK-103's jitter estimate is a two-lag relative, and compression pressure under
a transmission bottleneck (Kirby et al. 2015) is the mechanism behind short
captions repeating and long ones not.

## The horizon

The panel ran 300 invocations, which is 150 text states. That is long enough
to see the jitter, the early movement that twins share, the twins separating
and memory falling. It is too short to see whether memory stops falling or a
run covers its prompt's region.

The long follow-up (experiment `01a10613`) ran six of the panel's cells to
1,000 text states with five prompts by eight runs. At 1,000 text states memory
is still falling, too slowly to tell from a level, and runs have not covered
their regions. Either question would need runs of several thousand text
states: TASK-105 projects 1,800--11,000 for a run to cover its region.

A cell of 40 runs to 1,000 text states costs two to four GPU-days with
Flux2Klein, SD35Medium or ZImageTurbo. With Flux2Dev it costs 21 to 27, which
is why Flux2Dev is not in the follow-up. The panel took 19.5 days of wall
clock and the follow-up 20.

<!-- TODO(write-up): recheck the run times against the database: the panel's first run was inserted 2026-09-14 and its last invocation completed 2026-10-03; the follow-up ran 2026-10-04 to 2026-10-24 -->

The panel is 4x4. GLMImage was removed because it renders parts of the caption
as text in the image (TASK-94). Qwen3VL was removed because its captions of
early-step images exceed the 512-token encoder ceiling, and so do its smaller
variants' (TASK-101).

## What each task is for

| task                              | kind                    | serves                                                          |
| --------------------------------- | ----------------------- | --------------------------------------------------------------- |
| TASK-90                           | closed                  | the dataset both RQs need: 640 runs of 300 invocations          |
| TASK-103 jitter, offset, memory   | **primary description** | Results I, and both RQs as now stated                           |
| TASK-104 the long follow-up       | closed                  | six networks, five prompts by eight runs, 1,000 text states     |
| TASK-105 reading the follow-up    | **primary description** | memory falls slowly; no prompt forgotten, no region covered     |
| TASK-100 encoder truncation       | methods                 | share of captions cut at 512 tokens; measured, reporting open   |
| TASK-92 captioner decoding        | closed                  | why the captioner contributes no noise (decision-02)            |
| TASK-93 seed recording            | closed                  | attributable within-condition variation; RQ2 rests on it        |
| TASK-117 a model of the curves    | written up              | a trap model passes the out-of-sample test; three misses listed |
| TASK-116 content of the captions  | open, sample annotated  | survival and endings written up; hand labels are next           |
| TASK-118 embedder and judgement   | open, people's scores   | holds under BGE-M3, a model judge and on the images             |
| TASK-112, 113 seed and length     | closed                  | neither a fixed seed nor a quarter of the words moves jitter    |
| TASK-114, 115 predictors          | open, dataset complete  | 133 prompts by 3 runs on two networks; the fit is next          |
| TASK-111 text-only and history    | deferred                | the arms that move toward Kong et al.'s design                  |

The open tasks ask why the loop does what the description says. TASK-117's
model says what each of TASK-113's arms should show and how large an arm has to
be (`waiting-model.md`), and the arms' design is in `ablation-arms.md`. TASK-116
and TASK-118 run beside it on data already held. TASK-115's design, prompt set
and audit are in `many-prompt-dataset.md`, and the analysis TASK-114 will run on it,
set before the data, is in `prompt-predictors.md`.

## What the instrument is

None of this is a paper claim, but the results rest on it.

- every model output runs to its natural length (decision-01). Truncated
  captions take larger steps: step-to-step distance fell 13% once captions
  were complete (`caption-length-by-i2t-model.md`)
- diffusion step counts were chosen against a quality metric (TASK-83);
  Flux2Dev runs 12 steps
- every model is pinned to a revision (TASK-84)
- inference is batched, and a transient CUDA error retries the step (TASK-74,
  TASK-78, TASK-79; `model-optimisation-log.md`)
- the pipeline embeds only text, since every second state in an alternating network
  is already text

The audits (`panel-audit.md`, `follow-up-audit.md`) regenerated stored images,
captions and embeddings from their stored inputs. They found nothing in either
experiment that was not the loop's own doing.

## Standing constraints

- **Three rules for using the literature.** The older dynamics and
  statistics literature (variance components and variograms, ageing and trap
  models, iterated learning, serial reproduction) is stable and the thing to
  build on. Results about generative models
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
  within-condition variation attributable. It regenerates a step only
  approximately: two months on, the image comes back 0.012 from the stored one
  and its caption a jitter away (`drift-and-memory.md`, "Where the jitter comes
  from"). A run cannot be given seeds afterwards, which is why this landed
  before TASK-90 (TASK-93).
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
