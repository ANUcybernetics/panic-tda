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
| Jitter | Nugget of the variogram | The variance a step adds to a caption that the next step does not carry forward. It is the variogram's intercept at zero lag, read off a straight line through lags 1 and 2: `2 D(1) - D(2)`. Geostatistics attributes a nugget to measurement error or to variation finer than the sampling interval. Redrawing one caption at a new seed produces it (`analysis/seed_resample.py`), and so does any small change to the image, such as storing it at another quality (`drift-and-memory.md`, "Where the jitter comes from"). Tasks closed before 2026-12-09 call it seed noise, and the analysis code and its JSON call it `noise`. |
| A run's own offset | Between-run variance component, within prompt | Twin distance less the nugget: how far a run's history has taken it from the other runs of its prompt. |
| What the prompt fixes; prompt gap | Between-prompt variance component | Stranger distance less twin distance: the variance of the prompts' centres. With `k` runs per prompt it is the analysis-of-variance estimate `(MSB - MSW) / k`, from the mean squares between and within prompts. |
| Memory | Intraclass correlation, distance-based (dbICC), with the nugget removed, tracked over text states | The prompt's share of the variance that is not jitter: between-prompt over between-prompt plus between-run. `1 - twin / stranger` is the one-way ICC(1,1) of Shrout & Fleiss (1979) with traces in place of scalar variances, which Xu, Reiss & Cribben (2021) call the dbICC and Shou et al. (2013) the I2C2. Memory takes the nugget out of both distances first, so it is the intraclass correlation of where runs sit, not of single noisy captions. Like any intraclass correlation it belongs to the population sampled: a prompt's memory depends on which other prompts are in the set. Climate science partitions an ensemble of model runs the same way, into variance of the ensemble means and spread about them, and calls the comparison potential predictability (Yang, Anderson & Stern 1998). |
| Forgetting a prompt | Loss of dependence on the initial condition | Memory reaching 0: the runs of one prompt as far apart as runs of different prompts. The Gelman-Rubin diagnostic asks the same of Markov chains started from dispersed points, by comparing the variance between chains with the variance within them (Gelman & Rubin 1992). Its within-chain variance is taken over time. Here it comes from replicate runs at one text state, which does not assume a run has explored its region. |
| Displacement, `D(k)` | Semivariogram at lag `k`; half the time-averaged mean squared displacement | Mean cosine distance between two states of one run `k` text states apart (Matheron 1963; Michalet 2010 for the time average over lags). |
| Accumulated displacement | Semivariogram less the nugget | `D(k)` less the jitter. At lag 1 it is "what accumulates in a step". |
| Reached | Semivariogram as a share of its sill | Accumulated displacement over the level it has when a run's past says no more about where it is than another run of its prompt does. In the panel that level is the run's own offset. In the follow-up it is the distance from one run to another run of its prompt `k` states later, less the nugget, which is a pseudo cross-variogram between the two runs (Myers 1991). |
| Shared movement | Cross-variogram between two runs of a prompt | Half the mean inner product of the two runs' displacements over the same interval. As a share of accumulated displacement it is the correlation between the two displacement vectors. |
| Slowing as a run ages | Ageing | Displacement over a fixed lag depends on how old the run is, so the process is not stationary. This is why `D(k)` is taken from a stated text state on: averaged over a whole run it would mix the fast early part with the slow late part. Ageing is what trap models were built to describe (Bouchaud 1992). |
| Waits and jumps | Trap model (a continuous-time random walk with heavy-tailed waits) | A run holds a place for a wait drawn from `P(wait > x) = (1 + x / tau0)^-alpha` and then jumps to another place in its prompt's region. With `alpha` below 1 the waits have no mean, and a run that has waited long is probably in a long wait, which gives ageing with exponent `1 - alpha` (Monthus & Bouchaud 1996; Godrèche & Luck 2001). Fitted per network in `waiting-model.md`. |
| How typical a prompt is | Typicality under the loop's models (a proxy) | How near a prompt starts to where a network's runs end up: the cosine distance from the prompt's first caption to the mean of the network's panel runs at states 130--149. A larger distance is a less typical prompt. It is measured per network, and two networks agree on it more when they share a captioner than when they share a generator (`many-prompt-dataset.md`). Iterated learning (Griffiths & Kalish 2007) predicts that a chain moves toward its learners' prior, which is why it is a candidate predictor of memory in TASK-114. |
| Displacement growing more slowly than a random walk's | Subdiffusion | Mean squared displacement growing as `k^h` with `h < 1`, where a random walk gives `h = 1` (Metzler & Klafter 2000). The follow-up gives 0.43--0.53 (`analysis/minimal_model.py`). |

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
| Medoid | The actual data point nearest a cluster's centre, as opposed to a centroid, which is an average and need not correspond to any real point. Clusters here are labelled by their medoid's caption text, which is how a cluster gets a human-readable name. |
| Outlier / label `-1` | Density-based clustering algorithms may leave a point unassigned, labelled `-1`, when it does not sit in any dense region. This is why an "outlier rate" exists at all --- k-means and similar methods assign every point to a cluster by construction, so they cannot represent a point being *between* clusters. |
| PH | Persistent homology. Tracks topological features --- connected components, loops, voids --- appearing and disappearing as a distance threshold grows, summarised as a persistence diagram. |
| H0 / H1 / H2 | Homology dimensions: connected components, loops, and voids respectively. |
| Vietoris-Rips | The standard way of building a shape from a point cloud for persistent homology: connect any points closer than a threshold, then grow the threshold. |
| Persistence entropy | A single number summarising a persistence diagram, treating each feature's lifetime as a contribution to an entropy score. Low values suggest a few dominant long-lived features; high values suggest many short-lived ones. |
| Eta-squared | The proportion of variance in one variable explained by group membership in another. Used here to show that caption length is almost entirely determined by which image-to-text model produced it. |
| p10 / p90 | The 10th and 90th percentiles: the values below which 10% and 90% of observations fall. Useful for describing a distribution's spread without being distorted by extremes. |
| L2-normalised | Each vector scaled to unit length, placing all points on a sphere. Euclidean distance then becomes a monotone function of cosine similarity, and distances are bounded in [0, 2]. |
| Matryoshka embeddings | Embeddings trained so that truncating to fewer dimensions still yields a usable vector, allowing dimension to be traded against cost. |

## Still to confirm

- **PKB** --- referenced in TASK-73 as "PKB note 741". Meaning not established;
  ask Ben Swift.
