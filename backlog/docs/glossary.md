# Glossary

Terms, abbreviations and conventions used across this repository, its backlog
and its analysis outputs. Started 2026-08-13 by Sungyeon Hong while getting
oriented; additions welcome.

## Repository conventions

| Term | Meaning |
|---|---|
| `TASK-NN` | A numbered item in `backlog/tasks/`. Each file carries YAML front matter with an id, status, labels, dependencies and priority, followed by a description and acceptance criteria. Completed items move to `backlog/completed/`. |
| Acceptance criteria | The checklist at the foot of a task file, marked `- [ ] #1`, defining what has to be true for the task to count as done. Wrapped in `<!-- AC:BEGIN -->` / `<!-- AC:END -->` markers so tooling can find them. |
| `backlog/docs/` | Findings and records, as distinct from work to be done. For example the model timing log and the dataset inventories. |
| ADR | Architecture Decision Record --- a task or note that records a decision and its rationale rather than describing work. TASK-72, which switched the default text embedder to Qwen3 at 256 dimensions, is one. |
| `mise` | The tool-version manager used here. Erlang and Elixir are pinned through it, which is why commands are prefixed `mise exec -- mix ...`. |
| Ash | The Elixir framework providing the data model. Resources live in `lib/panic_tda/resources/`. |
| Snex | The library providing the persistent Python interpreter, so models stay loaded in GPU memory across calls. |

## Domain terms

| Term | Meaning |
|---|---|
| T2I / I2T | Text-to-image and image-to-text. The two model roles that alternate in a network. |
| Network | A list of models that cycle, each output feeding the next input. |
| Run | One trajectory: an initial prompt followed through a network for `max_length` steps. |
| Invocation | A single model inference event, with its input, output and timestamps. |
| Experiment | A batch specification: a network, prompts, embedding models and number of runs per prompt. |
| `max_length` | Number of model invocations per run. Because networks alternate text and image, the number of *text* states is roughly half this. |
| Cell | One combination of models in a factorial experiment --- a single text-to-image model paired with a single image-to-text model --- together with every run it contributes, across all prompts and all repeats. The long-horizon panel's "16 cells" are its 4 generators crossed with its 4 captioners, each holding 20 prompts × 2 runs = 40 trajectories. A cell is a *network* plus its runs within one experiment, and it is the unit in three separate senses: cells execute sequentially on the GPU, a cell is embedded and given its persistence diagrams as soon as it finishes, and the analysis fits one transition matrix per cell. |
| Panel | A factorial experiment: every text-to-image model crossed with every image-to-text model, run over the same prompts with the same number of repeats, so that model choice can be treated as an experimental factor. Named by its shape and size --- `balanced_panel_5x5`, the 4x4 long-horizon panel. |

## Distance statistics

The quantities `drift-and-memory.md` reads off distances between caption
embeddings: the name used in this repository, and the name the statistics
literature gives the same thing.

The embeddings are unit vectors, so the cosine distance between two of them is
half their squared Euclidean distance. A mean cosine distance between two draws
is then the variance the two do not share, summed over dimensions (the trace of
a covariance matrix), and mean distances partition the way sums of squares do
in an analysis of variance (Anderson 2001). The description is a nested
variance-components model with three levels: prompt, run within prompt, and
step within run.

| Term here | Standard name | Meaning |
|---|---|---|
| Twin distance | Within-group mean squared distance; ensemble spread | Mean cosine distance between two runs of one prompt at the same text state. It estimates the variance among the runs of a prompt, jitter included. |
| Stranger distance | Between-group mean squared distance | Mean cosine distance between runs of different prompts at the same text state. It estimates the total variance: between prompts, between runs, and jitter. |
| Jitter | Nugget of the variogram | The variance a step adds to a caption that the next step does not carry forward. It is the variogram's intercept at zero lag, read off a straight line through lags 1 and 2: `2 D(1) - D(2)`. Geostatistics attributes a nugget to measurement error or to variation finer than the sampling interval. Redrawing one caption at a new seed produces it (`analysis/seed_resample.py`), and on the one network checked, runs with one seed held fixed at every step keep about four fifths of it (`analysis/fixed_seed_check.py`). So it comes with redrawing an image, whether the seed changed or only the caption. Tasks closed before 2026-12-09 call it seed noise, and the analysis code and its JSON call it `noise`. |
| A run's own offset | Between-run variance component, within prompt | Twin distance less the nugget: how far a run's history has taken it from the other runs of its prompt. |
| What the prompt fixes; prompt gap | Between-prompt variance component | Stranger distance less twin distance: the variance of the prompts' centres. With `k` runs per prompt it is the analysis-of-variance estimate `(MSB - MSW) / k`, from the mean squares between and within prompts. |
| Memory | Intraclass correlation, distance-based (dbICC), with the nugget removed, tracked over text states | The prompt's share of the variance that is not jitter: between-prompt over between-prompt plus between-run. `1 - twin / stranger` is the one-way ICC(1,1) of Shrout & Fleiss (1979) with traces in place of scalar variances, which Xu, Reiss & Cribben (2021) call the dbICC and Shou et al. (2013) the I2C2. Memory takes the nugget out of both distances first, so it is the intraclass correlation of where runs sit, not of single noisy captions. Like any intraclass correlation it belongs to the population sampled: a prompt's memory depends on which other prompts are in the set. Climate science partitions an ensemble of model runs the same way, into variance of the ensemble means and spread about them, and calls the comparison potential predictability (Yang, Anderson & Stern 1998). |
| Forgetting a prompt | Loss of dependence on the initial condition | Memory reaching 0: the runs of one prompt as far apart as runs of different prompts. The Gelman-Rubin diagnostic asks the same of Markov chains started from dispersed points, by comparing the variance between chains with the variance within them (Gelman & Rubin 1992). Its within-chain variance is taken over time. Here it comes from replicate runs at one text state, which does not assume a run has explored its region. |
| Displacement, `D(k)` | Semivariogram at lag `k`; half the time-averaged mean squared displacement | Mean cosine distance between two states of one run `k` text states apart (Matheron 1963; Michalet 2010 for the time average over lags). |
| Accumulated displacement | Semivariogram less the nugget | `D(k)` less the jitter. At lag 1 it is "what accumulates in a step". |
| Reached | Semivariogram as a share of its sill | Accumulated displacement over the level it has when a run's past says no more about where it is than another run of its prompt does. In the panel that level is the run's own offset. In the follow-up it is the distance from one run to another run of its prompt `k` states later, less the nugget, which is a pseudo cross-variogram between the two runs (Myers 1991). |
| Shared movement | Cross-variogram between two runs of a prompt | Half the mean inner product of the two runs' displacements over the same interval. As a share of accumulated displacement it is the correlation between the two displacement vectors. |
| Slowing as a run ages | Ageing | Displacement over a fixed lag depends on how old the run is, so the process is not stationary. This is why `D(k)` is taken from a stated text state on: averaged over a whole run it would mix the fast early part with the slow late part. Ageing is what trap models were built to describe (Bouchaud 1992). |
| Displacement growing more slowly than a random walk's | Subdiffusion | Mean squared displacement growing as `k^h` with `h < 1`, where a random walk gives `h = 1` (Metzler & Klafter 2000). The follow-up gives 0.45--0.64 (`analysis/follow_up_premises.py`). |

References for this section. Bibliographic details were checked against the
publisher, PubMed or Project Euclid record on 2026-12-08. The dbICC, its
reduction to the I2C2 and the ensemble variances were read in the papers
themselves; the variogram, nugget and mean squared displacement definitions
were read in secondary sources; the cross-variogram reading of shared movement
is derived from its definition here and has not been checked against a text.

- Anderson, M. J. (2001). A new method for non-parametric multivariate analysis
  of variance. _Austral Ecology_ 26(1), 32--46.
- Bouchaud, J.-P. (1992). Weak ergodicity breaking and aging in disordered
  systems. _Journal de Physique I_ 2, 1705--1713.
- Gelman, A. & Rubin, D. B. (1992). Inference from iterative simulation using
  multiple sequences. _Statistical Science_ 7(4), 457--472.
- Matheron, G. (1963). Principles of geostatistics. _Economic Geology_ 58(8),
  1246--1266.
- Metzler, R. & Klafter, J. (2000). The random walk's guide to anomalous
  diffusion: a fractional dynamics approach. _Physics Reports_ 339, 1--77.
- Michalet, X. (2010). Mean square displacement analysis of single-particle
  trajectories with localization error: Brownian motion in an isotropic medium.
  _Physical Review E_ 82, 041914.
- Myers, D. E. (1991). Pseudo-cross variograms, positive-definiteness, and
  cokriging. _Mathematical Geology_ 23(6), 805--816.
- Shou, H., Eloyan, A., Lee, S., Zipunnikov, V. et al. (2013). Quantifying the
  reliability of image replication studies: the image intraclass correlation
  coefficient (I2C2). _Cognitive, Affective, & Behavioral Neuroscience_ 13(4),
  714--724.
- Shrout, P. E. & Fleiss, J. L. (1979). Intraclass correlations: uses in
  assessing rater reliability. _Psychological Bulletin_ 86(2), 420--428.
- Xu, M., Reiss, P. T. & Cribben, I. (2021). Generalized reliability based on
  distances. _Biometrics_ 77(1), 258--270.
- Yang, X.-Q., Anderson, J. L. & Stern, W. F. (1998). Reproducible forced modes
  in AGCM ensemble integrations and potential predictability of atmospheric
  seasonal variations in the extratropics. _Journal of Climate_ 11(11),
  2942--2959.

## Analysis methods

| Term | Meaning |
|---|---|
| EVoC | The clustering library used here, from the Tutte Institute --- the same lineage as UMAP and HDBSCAN. Built for clustering large sets of embedding vectors. Produces a *hierarchy* of cluster layers, layer 0 finest and later layers progressively coarser. |
| HDBSCAN | Hierarchical density-based clustering. Used for the SMC 2025 analysis, before EVoC. |
| Medoid | The actual data point nearest a cluster's centre, as opposed to a centroid, which is an average and need not correspond to any real point. Clusters here are labelled by their medoid's caption text, which is how a cluster gets a human-readable name. |
| Outlier / label `-1` | Density-based clustering algorithms may leave a point unassigned, labelled `-1`, when it does not sit in any dense region. This is why an "outlier rate" exists at all --- k-means and similar methods assign every point to a cluster by construction, so they cannot represent a point being *between* clusters. |
| PH | Persistent homology. Tracks topological features --- connected components, loops, voids --- appearing and disappearing as a distance threshold grows, summarised as a persistence diagram. |
| H0 / H1 / H2 | Homology dimensions: connected components, loops, and voids respectively. |
| Vietoris-Rips | The standard way of building a shape from a point cloud for persistent homology: connect any points closer than a threshold, then grow the threshold. |
| Persistence entropy | A single number summarising a persistence diagram, treating each feature's lifetime as a contribution to an entropy score. Low values suggest a few dominant long-lived features; high values suggest many short-lived ones. |
| FTLE | Finite-time Lyapunov exponent. In classical dynamics, the rate at which nearby trajectories diverge exponentially; a positive value indicates chaos. Estimated here by fitting a straight line to the log of mean pairwise distance over time. See TASK-73 for why it fits this data poorly. |
| MSM | Markov state model. Describes dynamics as jumps between discrete states with fixed transition probabilities, yielding dwell times, transition graphs and absorbing states. |
| Milestoning | In a Markov state model, assigning a point that lies between defined states to the last state it visited, so every timestep has a well-defined state. |
| Core set | The high-confidence dense interior of a cluster, used as a state in a Markov state model, as opposed to the cluster's diffuse edge. |
| Stationary distribution | The long-run distribution of where a system spends its time, independent of where it started. |
| Microstate | One cell of the fine partition a Markov state model is built on --- here a k-means cluster on the unit sphere, a few dozen to a few hundred per analysis. Microstates are not meant to be interpretable on their own; they are the bookkeeping from which metastable regions are derived. |
| Pooled partition | One microstate partition fitted over every cell's stationary frames and shared by all of them, each cell still getting its own transition matrix. A single cell holds too few frames to support a few hundred microstates on its own, and a shared partition puts every cell on the same ruler, which is what comparing metastable sets across cells requires. `msm_pipeline.py` does this by default; `--partition per-cell` is the comparison, not the analysis. |
| Lag time | The fixed time gap at which transitions are counted. A transition matrix is always "at lag τ", and a model's conclusions must not depend on which τ was chosen --- which is what implied timescales test. |
| Implied timescale | A relaxation time read off the transition matrix, computed as −τ / ln λ for each eigenvalue λ at lag τ. Its use is diagnostic: a valid model's implied timescales flatten as τ grows. Timescales still climbing at the largest usable lag mean the model has not resolved the dynamics, and the cell should be reported as unresolved rather than extrapolated. |
| PCCA+ | Perron Cluster Cluster Analysis. Groups the microstates into a handful of metastable regions using the slow eigenvectors of the transition matrix, so regions are defined *kinetically* --- by how rarely the system leaves them --- rather than geometrically by density. |
| Metastable region | A group of microstates the system stays within for a long time relative to its motion inside them. The stochastic-dynamics replacement for "attractor", which is a deterministic term and is not used for this system. |
| Private region | A metastable region whose frames come from only one or a few trajectories --- thick in frames, thin in trajectories. One run parked there fills it with within-region transitions, so it looks well sampled while the entries and exits an escape time rests on number one or two. Frames from a single run are not independent samples, so `msm_pipeline.py` reports each set's trajectory count and marks a set private below ten contributing trajectories, or when one holds over half its frames. Private regions across the ensemble are what non-ergodicity looks like: each run in its own corner, no shared stationary distribution, and escape times between regions undefined rather than merely imprecise. |
| Connected set | The largest strongly connected component of the count matrix, which is all an MSM is fitted on; microstates outside it are dropped. This is the only outlier mechanism a k-means partition has, and a blunt one: an isolated region is dropped from the model. `frames_unassigned_pct` in the coarse-graining diagnostic is what it cost. |
| Escape time | How long the system takes to get from one metastable region to another, computed as a mean first passage time from the transition matrix. RQ1's headline observable. It is not bounded by the trajectory length; what bounds it is the number of crossings the ensemble of trajectories contains --- see `escape-time-resolvability.md`. |
| Burn-in | The initial portion of a run, before the chain reaches its stationary regime, discarded before fitting. Measured here at roughly 50–75 text states, from the step-size and drift plateau. Burn-in is paid once per trajectory, so short trajectories spend a larger fraction of their frames on it. |
| Adjusted Rand index | A measure of agreement between two partitions of the same data, corrected so that chance agreement scores 0 and identical partitions score 1. Used to check that a clustering is a property of the data rather than of the particular sample it was fitted on. |
| Mixing time | How long a system takes to approach its stationary distribution --- a bounded-space alternative to a Lyapunov exponent. |
| Eta-squared | The proportion of variance in one variable explained by group membership in another. Used here to show that caption length is almost entirely determined by which image-to-text model produced it. |
| p10 / p90 | The 10th and 90th percentiles: the values below which 10% and 90% of observations fall. Useful for describing a distribution's spread without being distorted by extremes. |
| L2-normalised | Each vector scaled to unit length, placing all points on a sphere. Euclidean distance then becomes a monotone function of cosine similarity, and distances are bounded in [0, 2]. |
| Matryoshka embeddings | Embeddings trained so that truncating to fewer dimensions still yields a usable vector, allowing dimension to be traded against cost. |
| Hartigan level-set view | The view that clusters are the high-density regions of a distribution, so a point in a sparse region belongs to no cluster rather than being misassigned. This is the justification for reading a high outlier rate as real sparsity in the space rather than as a clustering failure. Referenced in TASK-75. |
| Spectral gap | The distance between the largest and second-largest eigenvalues of a transition matrix. A large gap means fast mixing; a small one means the system lingers in metastable regions. Used to estimate mixing time. |
| Detailed balance | The property that flow from state A to state B equals flow from B to A. Violations indicate directed, irreversible dynamics rather than equilibrium fluctuation. |
| Flux asymmetry | How far a pair of metastable sets is from detailed balance, measured as the normalised difference between the two directions' stationary flux: 0 is detailed balance, 1 is one-way flow. Computed on the coarse sets rather than the microstates, so it is the asymmetry the metastable-set analysis sees. It is the diagnostic that says whether fitting with `reversible=True` is free variance reduction or a distortion --- see `reversible-estimator.md`. |
| Difference-in-differences | A comparison design that measures how a quantity changes over time in one group relative to the change over the same period in a control group, so shared background trends cancel out. |

## Still to confirm

- **PKB** --- referenced in TASK-73 as "PKB note 741". Meaning not established;
  ask Ben Swift.
