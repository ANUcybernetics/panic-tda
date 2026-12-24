# How the loop moves: jitter, a run's own offset, and what the prompt fixes

The description of the two experiments, read off distances between caption
embeddings. The panel (experiment `01a09e21`, TASK-90) is 16 networks, 20
prompts, two runs per prompt and 150 text states per run. The long follow-up
(experiment `01a10613`, TASK-104) is six of those networks (Flux2Klein,
SD35Medium and ZImageTurbo, each with Moondream3 and Gemma4), five of the
prompts, eight runs per prompt and 1,000 text states per run. `panel-audit.md`
and `follow-up-audit.md` are the checks that the data underneath is sound, and
`checks-on-the-distances.md` is the check that the results do not depend on the
embedder.

| Data | Script | Numbers | Figures |
| --- | --- | --- | --- |
| the panel | `analysis/drift_memory.py` | `analysis/drift_memory.json` | `analysis/drift_memory/` |
| late steps redrawn at new seeds | `analysis/seed_resample.py` | `analysis/seed_resample.json` | |
| the follow-up | `analysis/long_follow_up.py` | `analysis/long_follow_up.json` | `analysis/long_follow_up/` |
| the analysis of variance of Hintze et al. | `analysis/hintze_table.py` | `analysis/hintze_table.json` | |
| the 5,000-invocation runs of April 2025 | `analysis/long_run_drift.py` | `analysis/long_run_drift.json` | `analysis/drift_memory/long_run.png` |

Intervals on the panel resample the twenty prompts, with the same resample
applied to every network. Intervals on the follow-up resample runs within each
prompt, so they hold for its five prompts and say nothing about prompts in
general.

## The description

A caption's embedding at a text state is three things added together:

    position = where its prompt sits in this network
             + the run's own offset from there
             + jitter, which the next step does not keep

Each part has a size, and the sizes come straight off distances between
embeddings. The embeddings are unit vectors, so cosine distance is half the
squared Euclidean distance and adds the way a variance does. Every quantity
below is a mean cosine distance or the difference of two. Nothing is clustered
or partitioned, and there is no lag to choose.

In standard terms this is a nested variance-components model with three levels:
prompt, run within prompt, and step within run. Its parts are estimated
from pairwise distances, as a distance-based analysis of variance estimates them
(Anderson 2001). The short names used below are this repository's.
`glossary.md`, "Distance statistics", maps each to its standard name and gives
the references.

![Distances between captions, averaged over the sixteen networks](../../analysis/drift_memory/picture.png)

The left panel shows all three parts. Two captions from runs of different
prompts (strangers) sit 0.59 apart, and that barely changes over a run. The two
runs of one prompt (twins) start 0.21 apart, and by the end they are 0.39
apart. Underneath both is the 0.034 of jitter in a single caption. So at the
end of a run:

| Part | Standard name | Size | Read off |
| --- | --- | --- | --- |
| jitter | nugget of the variogram | 0.034 | the part of a step the next step takes back |
| a run's own offset | between-run variance component | 0.36 | twin distance less the jitter |
| what the prompt fixes | between-prompt variance component | 0.19 | stranger distance less twin distance |

Memory is the last row as a share of the last two. That is the intraclass
correlation of runs within prompts, in its distance-based form (Xu, Reiss &
Cribben 2021), once the jitter is taken out. It is 1 while a prompt's two
runs coincide and 0 once they are as far apart as strangers. Over the first ten
text states it is 0.71, and over the last twenty 0.35.

The right panel is the same run compared with itself. Two states of one run are
further apart the longer the gap between them. At a gap of seventy states they
are 0.18 apart, still short of the 0.39 to the twin.

### Definitions

`D(k)` is the mean distance between two states of one run that are `k` text
states apart, taken from state 75 on. It is the run's semivariogram, which is
half its time-averaged mean squared displacement. Twin and stranger distances
are between runs at the same text state, in bins of ten states.

| Quantity | Standard name | How it is computed |
| --- | --- | --- |
| twin distance | within-prompt mean squared distance | mean distance between two runs of one prompt |
| stranger distance | between-prompt mean squared distance | mean distance between runs of different prompts |
| jitter | nugget | `2 D(1) - D(2)`: the line through lags 1 and 2, carried back to lag 0 |
| what accumulates in a step | semivariogram less the nugget, at lag 1 | `D(1)` less the jitter |
| a run's own offset | between-run variance component | twin distance less the jitter |
| what the prompt fixes | between-prompt variance component | stranger distance less twin distance |
| memory | intraclass correlation (dbICC) with the nugget removed | what the prompt fixes, over stranger distance less the jitter |
| accumulated displacement | semivariogram less the nugget | `D(k)` less the jitter |
| shared movement | cross-variogram between twins | distance from one twin early to the other twin late, less the mean of the twin distances at the two times |

## A step is four-fifths jitter

The mean distance between consecutive captions late in a panel run is 0.042.
Suppose a caption is a slow part moving by independent increments, plus a part
that is fresh at every step. Then one step is `w/2 + s` and two steps are `w + s`. The
fresh part `s`, the jitter, is twice the one-step distance less the two-step
distance. That comes to 0.034, which is 80% of a step. In every one of the
sixteen networks it is between 73% and 87%. What accumulates is 0.008 per step.

`analysis/seed_resample.py` checks that reading directly. It redraws one late
step of every network at a new seed, 528 steps in all. Each new image is
captioned in the stored step's own batch. If a step is an increment plus a fresh
part, two redraws of one caption should sit as far apart as two steps of the
stored run. They do: 0.049 against 0.052, a difference whose interval includes
zero (-0.006 to 0.002). Read off the redraws, the jitter at that step is 0.041
of a 0.045 step, which is 91% (84--97%). The chain's own estimate at the same
step is 85%. So four-fifths is the cautious figure.

The redraws show two more things. Five of the 528 gave the very caption the
run had produced, all five with Moondream3. In the Flux2Dev cells, 28 of the
40 images in each batch were left as stored. All 112 of their captions came
back identical, so changing part of a batch does not disturb the rest.

This is why the runs look busier than they are. Most of the difference between
one caption and the next is detail that the generator redraws at every step,
and none of it carries forward.

### Where the jitter comes from

The jitter is the captioner's response to small differences between images. A
new seed is one way to make such a difference, and not the only one.
`analysis/jitter_source.py` (TASK-113) takes 40 stored steps at text state 500
of the follow-up, for Flux2Klein with Gemma4 and with Moondream3, and replays
each with one thing changed. The table gives how far the caption moved, as a
share of the network's jitter (0.043 and 0.023), and how far the image moved,
as the root mean square difference in pixel values on a scale of 0 to 1.

| What changed | Gemma4: caption | Gemma4: image | Moondream3: caption | Moondream3: image |
| --- | --- | --- | --- | --- |
| nothing | 0 | 0 | 0 | 0 |
| nothing, against the image the run stored two months before | 0.99 | 0.012 | 0.78 | 0.014 |
| the same image, stored at AVIF quality 40 in place of 50 | 0.96 | | 0.80 | |
| a full stop added to or taken off the caption | 1.08 | 0.048 | 1.17 | 0.090 |
| one word dropped from the caption | 1.03 | 0.060 | 1.40 | 0.137 |
| one sentence dropped | 0.97 | 0.083 | 2.65 | 0.236 |
| a new seed | 1.21 | 0.233 | 1.55 | 0.282 |

With nothing changed the caption repeats exactly, in all 40 steps of both, so
within a session a step is deterministic given its inputs. Against the run
itself it is not. From the stored caption and seed the generator now gives an
image 0.012 from the stored one, about 3 levels in 255, in every step of both
networks, and that is enough to move the caption by 0.99 and 0.78 of a jitter.
Gemma4 gives the stored image its stored caption in all 40 steps and
Moondream3 in 23 of 40. What changed between the run and the replay has not
been identified. Any change to the image moves the caption by about one
jitter. With Gemma4 the size of the change makes little
difference: an image 0.048 away gives 1.08 and one 0.233 away gives 1.21.
Storing the same pixels at another quality is enough. Moondream3's captions
are 54 words against Gemma4's 213, so a dropped sentence is a large part of
one, and it moves the image as far as a new seed does.

### With the seed held fixed

`analysis/fixed_seed_check.py` (TASK-112) holds one seed at every step, for
three prompts at two seeds each, over 150 text states, on the same two
networks. The loop is then a deterministic map: a second process, and a pass
in which each image shared its batch with a different run, gave the same
captions at all 30 states compared in all twelve runs. What the map does
depends on the captioner.

| | Flux2Klein + Gemma4 | Flux2Klein + Moondream3 |
| --- | --- | --- |
| runs on a cycle by state 150 | 1 of 6, from state 124, period 6 | 6 of 6, from states 4--25, periods 1, 1, 1, 2, 4, 4 |
| step, states 50--150 | 0.040 | 0.004 |
| the same with a fresh seed | 0.047--0.050 | 0.034--0.036 |
| jitter, all states | 0.034--0.038 | not defined on a cycle |
| the same with a fresh seed | 0.041--0.044 | 0.026--0.033 |
| two seeds of a prompt, states 100--150 | 0.44 | 0.19 |
| two fresh-seed runs of a prompt, states 100--150 | 0.35 | 0.34 |
| two prompts with a fixed seed, states 100--150 | 0.59--0.63 | 0.60--0.62 |

With Moondream3 every run is on a cycle within 26 states, after 5 to 26
distinct captions, and half of them repeat a single caption from then on. Its
two seeds of a prompt end 0.19 apart and stay there, where fresh-seed twins
are 0.34 apart and separating. So with Moondream3 a new seed at each step is
what keeps a run moving. With Gemma4 the map keeps moving without one: five
of six runs never repeat a caption in 150 states, and the two seeds of a prompt
separate at least as fast as fresh-seed twins do. In these six runs the jitter
is four-fifths of its fresh-seed size. The arm of 40 runs beside a baseline of
40 (`ablation-arms.md`) puts it at 0.99 (0.92--1.06), with one run in 40 on a
cycle.

The replays give a reason for the difference. A Moondream3 caption sometimes
comes back unchanged from a slightly different image (7 of 40 after
re-encoding, 4 of 40 after a full stop), and a caption that reproduces itself
through its own image is a cycle of period 1. A Gemma4 caption of 213 words
came back unchanged from a changed image in none of 320 replays.

The pilot is two networks, six runs each, and one generator.

<!-- TODO(write-up): recheck against `analysis/jitter_source.json` and `analysis/fixed_seed_check.json` -->

## A run moves away from its twin, and memory falls slowly

Twins start from the same prompt, so the distance between them is what each
run's own history has added. In the panel, less the jitter, it is 0.16 over the
first ten states and 0.36 over the last twenty. Most of that opens early. Over
the last fifty states the twin distance is still rising, by 0.034 per hundred
states on average, and in fourteen of the sixteen networks the interval on that
slope includes zero.

Memory in the panel falls from 0.71 to 0.35. Fourteen networks end between 0.25
and 0.48. Two have nearly lost the prompt: Flux2Dev + Gemma4 at 0.08, whose
interval includes zero, and SD35Medium + Moondream3 at 0.13.

![Twin and stranger distance over time, by network](../../analysis/drift_memory/memory.png)

The follow-up carries six networks on to 1,000 text states. Averaged over the
six, memory is 0.53 over the first hundred text states, 0.39 over the second,
and 0.25 (0.21--0.30) over the last. The twin distance rises from 0.29 to 0.43
while the stranger distance falls from 0.59 to 0.57. The fall slows with every
hundred states but has not stopped: over states 400--1,000 memory still loses
about 0.05 per doubling of the run's length.

![Twin and stranger distance over 1,000 text states, by network](../../analysis/long_follow_up/memory.png)

Three courses were fixed before the follow-up ran. The fastest, at the rate of
the panel's last fifty states, would have brought twins to the stranger distance
by state 840, and in no network has that happened. The other two were memory
staying at its level and memory keeping its logarithmic course to about 0.16.
The six cells end between those two, at 0.25 from 0.39 at state 150.

Memory falls because twins keep separating, because strangers converge, or
both. Each network is judged on its rate per doubling over states 400--1,000.
The rate is said to show memory still falling if its interval is below zero.
It is said to show a level if the interval includes zero and the rate is
slower than the network's own over states 150--400. Otherwise the follow-up
cannot yet tell the two apart.

| Network | Memory at 150 | Memory at the end (95% interval) | Per doubling, states 400--1,000 | Result | Twins per doubling, 400--1,000 | Strangers, end over start |
| --- | --- | --- | --- | --- | --- | --- |
| Flux2Klein + Gemma4 | 0.41 | 0.23 (0.14--0.32) | -0.090 (-0.169 to -0.010) | keeps falling | +0.070 | 0.98 (0.93--1.03) |
| Flux2Klein + Moondream3 | 0.37 | 0.26 (0.18--0.34) | -0.020 (-0.068 to 0.028) | cannot yet be told | +0.003 | 0.93 (0.89--0.97) |
| SD35Medium + Gemma4 | 0.27 | 0.19 (0.07--0.33) | -0.033 (-0.099 to 0.025) | cannot yet be told | +0.012 | 0.92 (0.85--0.98) |
| SD35Medium + Moondream3 | 0.32 | 0.12 (0.07--0.18) | -0.076 (-0.158 to 0.010) | cannot yet be told | +0.018 | 0.92 (0.87--0.96) |
| ZImageTurbo + Gemma4 | 0.46 | 0.27 (0.17--0.38) | -0.067 (-0.133 to -0.009) | keeps falling | +0.034 | 0.97 (0.93--1.01) |
| ZImageTurbo + Moondream3 | 0.48 | 0.44 (0.36--0.52) | -0.007 (-0.064 to 0.044) | cannot yet be told | +0.004 | 0.95 (0.92--0.99) |

Memory at the end is the mean over states 900--999. In no network does its
interval reach zero, so no network has forgotten its prompts.

The two Gemma4 networks with falling memory are the two in which twins are
still separating. On the course of their last 600 states, memory reaches zero
near state 5,900 in Flux2Klein + Gemma4 and near state 17,000 in ZImageTurbo +
Gemma4. In the other four, twins have stopped separating as far as the data
can tell: under 0.02 per doubling, against 0.03--0.05 over the panel's
horizon. What memory loses there it loses because strangers converge. In none
of the six can a level be told from a slow fall. A rate per doubling over 1.3
doublings has an interval 0.10--0.17 wide, which covers both none and the
rate the network was falling at before.

## Prompts differ by more than networks do

Averaged over the panel's networks, memory at the end is 0.64 for "a red apple
on a wooden table". For "a city slowly turning into a forest" it is 0.12. Single
objects are at the top, and the abstraction and the transformation are at the
bottom. The middle is not all where one would guess: "a man standing in a
doorway" is fifth from last.

Across the 320 prompt-and-network pairs, the prompt accounts for 18% of the
variation in end-of-run twin distance and the network for 10%. The rest belongs
to the pair itself, which is a single twin distance and therefore noisy.

![Memory after 150 text states, by prompt](../../analysis/drift_memory/prompts.png)

The order does not hold to 1,000 states. Averaged over the follow-up's six
networks, memory at the end is 0.33 for the red apple, 0.29 for the man in the
doorway, 0.28 for the firefighters, 0.25 for the city turning into a forest and
0.10 for the train station. At 150 states in the panel, over all 16 networks,
these five ranked apple, firefighters, train station, doorway, city (0.64, 0.52,
0.40, 0.24, 0.12). The city had already fallen to 0.25 by state 150 in the six
networks and has not moved since. The train station was at 0.35 at state 150 and
is the one prompt still falling steadily
(`analysis/long_follow_up/prompts.png`). Within a network a single prompt ranges
widely: firefighters end at 0.86 in ZImageTurbo + Moondream3 and 0.00 in
Flux2Klein + Gemma4.

<!-- TODO(write-up): recheck the per-prompt memory and ranks against `analysis/drift_memory.json` (`prompts.by_prompt`) and `analysis/long_follow_up.json` -->

## A few runs from different prompts arrive at a common place

In the panel the stranger distance falls from 0.612 to 0.585 over a run, a 4%
drop. In eleven networks the interval on that change includes no change at all.
The other five are three of the four Flux2Dev networks and three of the four
JoyCaption ones, one network being both. Each is down 6--8%. In the follow-up it
falls 5--8% over 1,000 states in four of the six networks, all with intervals
that exclude no change, and in neither of the other two can the change be told
from none.

This is the test of the claim that these loops converge on generic motifs
whatever they start from (Hintze et al., Patterns 2025), and the fall is not
prompts drifting together as a body. A second embedder does not show it: under
BGE-M3 the follow-up's stranger distance ends at 0.96--1.05 of where it starts.
A judge who reads the captions finds that under 1% of pairs of runs of different
prompts share a subject or a setting early and 8% do late, while the median pair
does not change. One pair of runs from different prompts ends at the same scene.
`checks-on-the-distances.md` has both checks and their figures.

Memory still falls after state 400 in all six networks under BGE-M3, at
0.00--0.08 per doubling. So the fall in memory holds under both embedders, and
its attribution to strangers converging in four networks does not.

<!-- TODO(write-up): recheck the convergence figures against `analysis/embedder_robustness.json` and `analysis/judged_similarity.json`, and replace the model judge's scores with people's when TASK-118 has them -->

## Within a run, displacement grows slowly and slows with age

Late in a panel run, two of its states 70 apart are 0.175 apart, which less the
jitter is 0.14 of accumulated displacement. In all sixteen networks it is still
growing at the longest separations the run allows. The accumulated displacement
at separations of 60--74 is 1.27--1.59 times what it is at 30--44. A plateau
would give 1 and a random walk 1.8.

If a run stays inside the region its prompt gives it, the ceiling on this
displacement is the run's own offset. Two states of one run, once they share
nothing but the prompt, are in the position of two independent runs of that
prompt. Against that ceiling the panel's runs have covered 39% in seventy states
(23--59% by network).

![Distance between two states of one run, by network](../../analysis/drift_memory/displacement.png)

In the follow-up, displacement is measured from state 150 on, out to a
separation of 500 states. The ceiling it is set against is the distance from one
run at a state to one of its twins 500 states later, over the same pairs of
states. At a separation of 500, a run's displacement less the jitter is 42--65%
of that ceiling. In no network and in no resample does it reach 90%.

| Network | Reached at 70 | at 150 | at 300 | at 500 (95% interval) | Per doubling of separation | Projected to reach 90% |
| --- | --- | --- | --- | --- | --- | --- |
| Flux2Klein + Gemma4 | 19% | 30% | 45% | 59% (49--69%) | 0.16 | 1,900 (1,100--4,700) |
| Flux2Klein + Moondream3 | 23% | 34% | 47% | 59% (50--68%) | 0.14 | 2,400 (1,300--5,900) |
| SD35Medium + Gemma4 | 20% | 29% | 41% | 52% (42--64%) | 0.13 | 4,500 (1,700--20,000) |
| SD35Medium + Moondream3 | 27% | 38% | 52% | 65% (57--73%) | 0.15 | 1,800 (1,100--3,400) |
| ZImageTurbo + Gemma4 | 13% | 20% | 29% | 42% (32--51%) | 0.11 | 11,000 (3,700--73,000) |
| ZImageTurbo + Moondream3 | 20% | 29% | 41% | 53% (41--65%) | 0.13 | 4,100 (1,600--24,000) |

The share reached has grown by a steady amount each time the separation
doubles, from 100 states to 500. The projection carries that course on to
90%. It is a guess at the order of magnitude: two to twenty times the run's
length. The lower bound the data does give is 500 states in every network.

![Displacement within a run against the distance to a twin at the same separation](../../analysis/long_follow_up/displacement.png)

Displacement has not stopped. In the follow-up, accumulated displacement at
separations of 400--500 is 1.31--1.47 times what it is at 200--300, against 1
for a plateau and 1.8 for a random walk.

Movement slows as a run ages. In the panel, two states 25 apart are 0.186 apart
when the first of them falls in the first 25 states of a run. For each later
block of 25 the figure is 0.141, 0.126, 0.116 and 0.106, which is why the
panel's settled figures are taken from state 75 on. In the follow-up, two states
fifty apart are 0.16--0.24 apart in the first hundred states and 0.06--0.12 in
the last hundred. So a run slows down without stopping, inside a region it has
not yet covered.

## Twins move together early and separately late

How far the two runs of a prompt move together can be measured in the panel.
Take the distance from one twin early to the other twin late, less the mean of
the twin distances at the two times. Over the first seventy states, 24% of a
run's displacement is shared with its twin. By network that is 11--35%, and
above zero in all sixteen. Between states 80 and 145 it is 4%, with an interval
that includes zero in thirteen networks.

A prompt has somewhere it goes in a given network, and both its runs head
there early on. After that, each run's movement is its own.

## Each prompt's centre, and whether its runs share one region

In the follow-up a prompt's centre is the mean of its eight runs, over windows
of a hundred states. It moves early and then stops. Its distance from where it
was over the first hundred states grows to 0.05 by state 300 and 0.11 by the
end, but from states 400--499 to the end it moves more than twice what sampling
eight runs alone would show in only 2 of the 30 prompts and networks. The runs
keep spreading about it, from 0.11 (states 100--199) to 0.16 (the last hundred).

What sits at a centre can be read off the caption nearest it. "A red apple on a
wooden table" centres on a single red apple in Flux2Klein + Gemma4 and in
SD35Medium + Gemma4, and on a grid of 36 identical red apples in ZImageTurbo +
Moondream3. "Firefighters responding to a building fire" centres on five
firefighters in front of a fire truck in ZImageTurbo + Moondream3. In Flux2Klein
+ Gemma4 it centres on railway tracks into a sunset, which is where its memory
of 0.00 comes from.

Whether eight runs sit in one region or several is tested with SigClust (Liu
et al., JASA 2008). The best split of the eight run means over the last
hundred states is compared with the best split of eight draws from one
Gaussian, whose covariance is the network's pooled spread of runs about their
prompt's centre. 18 of the 30 prompt-and-network pairs are consistent with one
region. The other twelve split at p < 0.05, against 1.5 expected by chance,
and they split in two ways.

- **A core and the rest**, in seven. Several runs have gone to the same place,
  closer to each other than two consecutive captions of one run, and the rest
  are as spread as any. Five of the eight city runs in SD35Medium + Gemma4
  are at one spiral galaxy, and five in Flux2Klein + Gemma4 at one road
  through evergreen trees. Six of the eight apple runs in ZImageTurbo +
  Moondream3 are at the grid of apples. Three city runs in SD35Medium +
  Moondream3 are on the flat yellow field the audit found. The train station
  has a core of two or three in both SD35Medium + Moondream3 and ZImageTurbo +
  Moondream3. In ZImageTurbo + Moondream3 all eight firefighter runs are
  within 0.06 of each other: one place, which the test splits into two.
- **Two regions**, in five. Both groups are as loose as an ordinary prompt's
  runs, and the groups lie further apart than the runs within them. The
  doorway and the train station in Flux2Klein + Moondream3, the firefighters in
  SD35Medium + Gemma4 and in ZImageTurbo + Gemma4, and the city in ZImageTurbo
  + Gemma4.

Eight of the twelve were already split at states 400--499. So for some prompts
the region is not one region, and a few have places that take several runs
and keep them. Twin distance, and so memory, averages over that structure.

## The runs of a network are not alike

The averages cover runs that behave very differently. In the panel, compare a
run's mean position over states 75--79 with its mean over its last five. By that
measure 43 of the 640 runs have not moved beyond what jitter alone would put
between two such means. Another 167 have moved more than a third of the stranger
distance. ZImageTurbo has the most runs that stay put (27 of its 160) and
SD35Medium the most that travel (67 of its 160).

Movement within a run is uneven too. The distance between a run's mean over five
states and over the next five is skewed: its mean is 1.3 to 1.8 times its median
in every network. Jumps are part of the movement.

## What the generator sets and what the captioner sets

The table gives how much further apart two of the panel's captions sit when they
differ in one thing, over and above the distance between twins. That distance is
0.25 over the first 25 states and 0.39 over the last.

| Swap | First 25 states | Last 25 states |
| --- | --- | --- |
| the prompt | 0.36 | 0.19 |
| the generator | 0.07 | 0.07 |
| the captioner, as embedded | 0.11 | 0.13 |
| the captioner, its mean vector removed | 0.06 | 0.07 |

A different captioner writes differently whatever the image, and an embedding
picks that up. Removing each captioner's mean vector takes out its way of
writing, and what is left is the same size as swapping the generator. On this
measure the two halves of the loop count about equally towards where a caption
ends up, and both count for much less than the prompt.

![How far apart two captions sit, by what they share](../../analysis/drift_memory/ladder.png)

They set different things about how a caption moves. Across the four-by-four
panel:

| Quantity | Range over networks | Generator | Captioner | Both together |
| --- | --- | --- | --- | --- |
| jitter | 0.022--0.050 | 19% | 75% | 6% |
| what accumulates per step | 0.005--0.013 | 78% | 12% | 11% |
| a run's own offset at the end | 0.28--0.45 | 31% | 18% | 51% |
| memory at the end | 0.08--0.48 | 28% | 22% | 50% |

On these embeddings the captioner sets most of the jitter: 0.046 with Gemma4,
0.027 with Moondream3. The generator sets how much of a step is kept: 0.012 with SD35Medium, 0.006 with
ZImageTurbo. Those two shares are well determined. Resampling prompts leaves
the captioner with 64--81% of the jitter and the generator with 59--84% of what
is kept.

Memory and offset belong to the pairing more than to either model. With
sixteen networks and no replication, the intervals on those shares run from
near zero to over a half. The panel cannot say more than that.

How much of the jitter is the captioner's depends on the embedder. The same
division of the settled jitter, from state 75 on:

| Embedding | Generator | Captioner |
| --- | --- | --- |
| captions, Qwen3Embed | 19% (12--26) | 75% (64--81) |
| captions, EmbeddingGemma 2 | 34% (23--44) | 61% (48--71) |
| captions, BGE-M3 | 40% (28--50) | 43% (30--55) |
| images, EmbeddingGemma 2 | 51% (37--66) | 42% (29--52) |

Both models affect the jitter on all four. That the captioner affects it more
holds clearly on two of the three caption embedders.

### The analysis of variance of Hintze et al.

They ran four generators with four captioners, 40 runs of 100 steps each, and
put each run's mean distance between consecutive embeddings through a two-way
analysis of variance. The panel cut to 100 steps has the same shape. Share of
the variance between runs:

| Data | Generator | Captioner | Pairing |
| --- | --- | --- | --- |
| Hintze et al. | 0.2% | 13.6% | 0.8% |
| captions, Qwen3Embed | 19% (14--26) | 18% (13--25) | 2% |
| captions, EmbeddingGemma 2 | 26% (20--34) | 9% (5--15) | 2% |
| captions, BGE-M3 | 24% (18--32) | 7% (4--13) | 4% |
| images, EmbeddingGemma 2 | 25% (21--32) | 11% (6--18) | 2% |

The captioner's share is about theirs. The generator's is far larger, so the
captioner does not dominate here. Of the captioner's effect on step size,
89--97% is an effect on jitter; of the generator's, 52--76%. Why the generator
counts for so little in their data is not known. Their four are all Stable
Diffusion models or relatives of them, and the panel's come from three families
(Stable Diffusion 3.5, FLUX.2 twice, and Z-Image).

## The panel by network

Run offset and prompt gap are at the end of the run. Reached is the
accumulated displacement at a separation of seventy states, as a share of the
run offset. Static and mobile count runs out of 40.

| Network | Step | Jitter share | Accumulates per step | Run offset | Prompt gap | Memory (95% interval) | Reached | Static | Mobile |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flux2Dev + Gemma4 | 0.053 | 0.85 | 0.008 | 0.45 | 0.04 | 0.08 (-0.04--0.19) | 37% | 1 | 15 |
| Flux2Dev + JoyCaption | 0.041 | 0.84 | 0.006 | 0.31 | 0.21 | 0.40 (0.31--0.48) | 41% | 1 | 8 |
| Flux2Dev + Moondream3 | 0.028 | 0.79 | 0.006 | 0.31 | 0.20 | 0.39 (0.29--0.50) | 31% | 1 | 4 |
| Flux2Dev + Qwen25VL | 0.036 | 0.75 | 0.009 | 0.36 | 0.24 | 0.40 (0.27--0.52) | 41% | 0 | 9 |
| Flux2Klein + Gemma4 | 0.054 | 0.86 | 0.008 | 0.34 | 0.22 | 0.40 (0.26--0.55) | 46% | 6 | 12 |
| Flux2Klein + JoyCaption | 0.039 | 0.82 | 0.007 | 0.30 | 0.25 | 0.46 (0.34--0.57) | 36% | 0 | 5 |
| Flux2Klein + Moondream3 | 0.030 | 0.74 | 0.008 | 0.40 | 0.13 | 0.25 (0.14--0.36) | 33% | 0 | 9 |
| Flux2Klein + Qwen25VL | 0.040 | 0.74 | 0.010 | 0.36 | 0.23 | 0.40 (0.24--0.53) | 43% | 0 | 12 |
| SD35Medium + Gemma4 | 0.062 | 0.81 | 0.012 | 0.37 | 0.16 | 0.30 (0.19--0.42) | 59% | 1 | 22 |
| SD35Medium + JoyCaption | 0.046 | 0.78 | 0.010 | 0.39 | 0.20 | 0.34 (0.17--0.50) | 39% | 3 | 12 |
| SD35Medium + Moondream3 | 0.050 | 0.73 | 0.013 | 0.45 | 0.07 | 0.13 (0.01--0.26) | 43% | 1 | 18 |
| SD35Medium + Qwen25VL | 0.050 | 0.77 | 0.012 | 0.41 | 0.18 | 0.31 (0.17--0.46) | 46% | 2 | 15 |
| ZImageTurbo + Gemma4 | 0.049 | 0.87 | 0.006 | 0.36 | 0.21 | 0.36 (0.22--0.50) | 33% | 9 | 7 |
| ZImageTurbo + JoyCaption | 0.035 | 0.85 | 0.005 | 0.30 | 0.24 | 0.45 (0.34--0.56) | 32% | 3 | 8 |
| ZImageTurbo + Moondream3 | 0.031 | 0.81 | 0.006 | 0.28 | 0.26 | 0.48 (0.34--0.61) | 38% | 9 | 8 |
| ZImageTurbo + Qwen25VL | 0.033 | 0.79 | 0.007 | 0.36 | 0.24 | 0.40 (0.25--0.55) | 23% | 6 | 3 |

## The two experiments agree at 150 text states

For the six networks and five prompts the two share, the follow-up's first 150
text states are measured exactly as the panel was. If the two are the same
process, the panel's two runs of a prompt are exchangeable with the
follow-up's eight. That is tested by shuffling each prompt's ten runs between
the two and recomputing.

Memory at the start and at state 150, the run's own offset, the prompt gap and
displacement at seventy states all agree. No network has a p-value under 0.1
on any of them. Memory at 150 is 0.41 in both for Flux2Klein + Gemma4, and
otherwise differs by 0.04--0.16 in either direction. The panel had one pair of
runs per prompt, which is noisy enough to account for that.

Step size and jitter agree in the Gemma4 networks and not in all of the
Moondream3 ones. In Flux2Klein + Moondream3 the panel's step is 0.027 against
the follow-up's 0.037 (p < 0.001, jitter p = 0.001). In SD35Medium + Moondream3
the panel's is higher, 0.061 against 0.050 (p = 0.02). In ZImageTurbo +
Moondream3 it is higher by 0.009, which is within chance (p = 0.1). Checked and
ruled out: the code that generates and captions is unchanged between the two
launches, and the configs differ only in prompts, runs and length. Moondream3
captions one image at a time, so what shares its batch cannot touch it. Every
generator pads its text to a fixed 512 tokens, so a batch's other captions
cannot touch an image either. The differences point in opposite directions under
different generators, which a change in Moondream3 itself would not do. Six
cells and seven quantities make 42 comparisons, of which about two would fall
below p = 0.05 by chance, so SD35Medium + Moondream3's p = 0.02 on step and 0.04
on jitter are within chance. Flux2Klein + Moondream3's step and jitter are
beyond it and are left unexplained. The panel's runs in that cell repeat a
caption on 4.2% of late steps against the follow-up's 2.3%, but repeats account
for little of the gap: the panel's runs also move less between them. In the
other five cells no quantity differs by more than 42 comparisons would produce
by chance (smallest p = 0.02).

<!-- TODO(write-up): recheck the p values and the count of comparisons against `analysis/long_follow_up.json` (`panel_comparison`) -->

## Runs counted separately

Two kinds of run fall outside the description, and every number above includes
them.

### Runs that freeze

A caption that repeats exactly from one text state to the next is a step in
which nothing moved at all. Late in a panel run that is 8.6% of steps in
Flux2Dev + Moondream3, 5.0% in ZImageTurbo + Moondream3 and 3.3% in Flux2Klein +
Moondream3. Everywhere else it is 1.5% or less. It goes with the captioner that
writes the shortest captions. After state 75, 134 runs repeat a caption at least
once, and three repeat for more than half of it. In the follow-up, Moondream3
runs repeat a caption on 3.3--5.8% of late steps, and no run repeats for half
its length. Short captions are enough to produce it: Gemma4 asked for three
sentences, about Moondream3's length, repeats on 2.1% of late steps with
Flux2Klein, where at its usual length it never does (`ablation-arms.md`, "With
shorter captions").

### Runs that simplify

In the panel three runs slide into a flat field of one colour: one black, two
lime green, all with Gemma4. Seven spend a third or more of their length on
images with almost nothing in them, such as a white-to-black gradient or a black
half beside a red half. Five of those seven are Flux2Dev runs and five are
Gemma4 runs. `panel-audit.md` lists them and how each got there. Leaving out the
prompts with such a run changes memory at the end by 0.02 at most in the three
networks that have them. Flux2Dev + Gemma4 goes from 0.08 to 0.10, so its low
memory is not their doing.

In the follow-up ten runs reach flat fields of one colour, nine of them in
SD35Medium + Moondream3 (`follow-up-audit.md`). Leaving those runs out moves
memory at the end from 0.12 to 0.10 in SD35Medium + Moondream3, and from 0.23 to
0.26 in Flux2Klein + Gemma4 for its one.

## What the old 5,000-invocation runs add

The project has one dataset deep enough to see where the displacement curve
goes: 128 runs of 2,500 text states from April 2025, measured the same way by
`analysis/long_run_drift.py`. It is a different loop in every respect that
affects the numbers. The models are older and the captions are ten to
twenty-two words. No seeds were recorded, the embedding model is a different
one, and the two prompts ("yeah" and "nah") have no content. So it shows what
a loop of this kind can do over a long horizon, and says nothing about the
panel's own figures.

| Network | Exact repeats | Jitter share | Reached at 150 | Reached at 1,250 |
| --- | --- | --- | --- | --- |
| FluxSchnell + BLIP2 | 53% | 59% | 46% | 86% |
| FluxSchnell + Moondream | 30% | 65% | 36% | 79% |
| SDXLTurbo + BLIP2 | 30% | 65% | 68% | 107% |
| SDXLTurbo + Moondream | 2% | 73% | 96% | 98% |

Reached is a run's accumulated displacement as a share of the distance to
another run of the same prompt, both less the jitter.

![Displacement within a run over 1,250 text states](../../analysis/drift_memory/long_run.png)

In all four networks a single run's displacement climbs to the distance between
independent runs, so a run does not keep a region of its own for ever. How
long the climb takes varies by more than an order of magnitude. SDXLTurbo +
Moondream is there within 200 text states, and the two FluxSchnell networks
are still short of it at 1,250. A step is again mostly jitter that the next
step takes back, 59--73% here.

One network converges. In SDXLTurbo + BLIP2 the distance between runs falls from
0.82 to 0.61 over the 2,500 states. It is also why that network's figure passes
100%: the ceiling is falling while the run moves.

These runs cannot speak to prompt memory. With prompts that have no content,
twins and strangers are the same distance apart after the first 250 states.

The panel's and the follow-up's runs are slower than these, and they are the
ones whose prompts have content.

## What the description explains and what it leaves out

Watching the runs, the description accounts for:

- captions and images that change at every step without the run going anywhere
  (the jitter)
- a run that is still recognisably about its prompt after 2,000 invocations
  (the prompt gap)
- two runs of a prompt that end up as different pictures of related things (the
  offset)
- an apple that stays an apple while nostalgia goes anywhere (memory by prompt)
- SD35Medium runs that keep travelling and ZImageTurbo runs that sit still
  (what the generator keeps of a step)

It leaves out:

- How a run moves, as distinct from how far. A run that holds a scene for sixty
  states and then changes it, and one that changes a little at every step, can
  have the same displacement curve. `waiting-model.md` fits models that tell
  them apart.
- Where runs go. The Flux2Dev + Gemma4 network ends most of its runs in
  high-contrast red and black. A person sees that at once; here it shows only
  as the lowest memory in the panel. TASK-116 reads the captions for content.
- The runs that simplify, which are counted but not predicted.
- Anything about the images. Only captions are embedded
  (`checks-on-the-distances.md` reads compressed image size the same way).

## What is still open

- Whether memory ends above zero. Four networks have stopped losing it to
  twins separating, and over 1.3 doublings a slow fall cannot be told from a
  level. Runs to about 4,000 text states would measure the rate over three
  doublings.
- How long a run takes to cover its region. The lower bound is 500 states,
  and the logarithmic course of the follow-up's own curve puts it at 1,800 to
  11,000.
- People's judgement of similarity. A second embedder and a model judge agree
  with Qwen3Embed's ranking of pairs, and no person has scored a pair yet
  (`checks-on-the-distances.md`).

## The research questions

RQ1, memory and movement. Each prompt-and-network pair has its own region. For
some prompts the region is wide enough that it is no longer distinct from its
neighbours. There is no shared region that runs from different prompts fall
into, though a few runs arrive at a common place. The data says how wide the
regions are (the run offset), how far apart (the prompt gap) and how fast a run
explores its own (the displacement curve). Over 1,000 text states no prompt is
forgotten, memory keeps falling more slowly than at first, and a run covers no
more than two-thirds of its region in 500 states. Some prompts have places that
several runs go to and stay. They are particular to one prompt in one network.

RQ2, attribution. For where a caption ends up, neither the captioner nor the
generator dominates once the captioner's way of writing is set aside. For how it
moves, both affect the jitter and the generator sets what is kept.
