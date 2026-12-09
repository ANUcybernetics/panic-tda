# What a run keeps of its first caption, and what it ends up describing

TASK-116. The distances in `drift-and-memory.md` say how far a caption has
moved. This reads the captions for what changed, on the panel (experiment
`01a09e21`, 16 networks, 150 text states) and the long follow-up (experiment
`01a10613`, 6 networks, 1,000 text states).

| What | Script | Numbers |
| --- | --- | --- |
| captions as bags of words | `analysis/caption_words.py` | `analysis/caption_words.json` |
| the annotation and its checks | `analysis/caption_annotation.py` | `analysis/caption_annotation.json` |
| what the annotations say | `analysis/caption_content.py` | `analysis/caption_content.json` |

## In short

- A caption's objects go about as fast as memory does. A third are gone after
  one step, half within 3 to 18 text states, and about a quarter are left at
  state 149. Colours go faster. Whether anyone is in the picture lasts
  longest.
- No ending is shared across networks. Each network has a few things its runs
  drift toward, and the most common of them reaches about half of the prompts
  and a third of the runs.
- People leave the picture with Gemma4 and stay with JoyCaption.
- For the prompts with people as their subject, the share of captions with a
  man and with a woman does not shift over 150 states.
- The annotator has not been checked against people's labels. Every figure
  from the annotations describes its reading of the captions.

## The annotation

Gemma4, read as text only, fills one JSON object per caption: objects as
nouns in the caption's own words, colour words, the setting, indoors or not,
the caption's word for the kind of image, whether anyone is present with the
number, gender and age the caption states, and evaluative words. The sample is
every run at text states 0, 1, 2, 5, 10, 20, 50, 100 and 149 for the panel, and
at those up to 100 and at 150, 250, 400, 650 and 999 for the follow-up: 8,880
captions.

Every reply parses and has every field. Of the words it lists, 99.98% of the
objects, 99.8% of the colours and 99.7% of the evaluative words are words of
the caption. It names a medium for 10% of captions that have no word for one.
Against fixed word lists it agrees on whether anyone is present in 90% of
captions, on a man in 98% and on a woman in 99%.

A sheet of 100 captions for hand labelling is in
`analysis/caption_annotation/for_people.json`, and no one has labelled it yet.
The annotations are in `output/caption_annotation/annotations.jsonl`, which is
not tracked. Skin tone is not in the schema: captions state it in 0--9% of
cases by captioner, so it would have to be read from the images.

## Survival

For each run, the objects in the annotation of its first caption are followed
through the later states. Survival is the share still listed, less the share
that a run of another prompt on the same network lists at that state, scaled
so that no loss is 1. That is how memory is read. Colours are followed the
same way, and whether the scene is indoors and whether anyone is present as
single values that either match the first caption or do not. A synonym counts
as a loss and an object list stops at twelve, so the figures for objects are
lower bounds. Each figure is the median over networks, with the range.

| Text state | Objects | Colours | Indoors | Anyone present |
| --- | --- | --- | --- | --- |
| panel, 1 | 0.67 (0.60--0.74) | 0.58 (0.48--0.68) | 0.75 (0.49--0.94) | 0.95 (0.85--1.00) |
| panel, 20 | 0.40 (0.25--0.49) | 0.32 (0.12--0.47) | 0.57 (0.28--0.93) | 0.81 (0.64--0.95) |
| panel, 149 | 0.23 (0.09--0.33) | 0.15 (0.04--0.34) | 0.35 (0.10--0.77) | 0.73 (0.33--0.95) |
| follow-up, 150 | 0.23 (0.18--0.32) | 0.23 (0.05--0.33) | 0.50 (0.02--0.63) | 0.73 (0.19--0.92) |
| follow-up, 999 | 0.11 (0.02--0.23) | 0.10 (0.01--0.24) | 0.30 (-0.14--0.60) | 0.46 (0.06--0.79) |

Objects fall to half in 2.8--18 text states in the panel, with a median of 6.6,
and colours in 1.0--5.4. SD35Medium stands apart, with a median of 3.2 states
against 6.5--8.4 for the other three generators. By captioner the medians are
4.5--7.6. The follow-up's five prompts give longer
half-lives on the same networks, 4.4--26 states.

The prompt's own words outlast the rest of the first caption
(`caption_words.py`, on every caption, by words alone). Of the prompt's words
0.77--0.93 survive the first step, 0.39--0.73 are there at state 20,
0.14--0.50 at state 149 and 0.04--0.35 at state 999. Of the first caption's
other content words 0.44--0.59 survive the first step and 0.05--0.24 are
there at state 149.

The medium is not followed. Moondream3 names one in 3% of captions and
Qwen25VL in 17%, and Gemma4 and JoyCaption nearly always say photograph.

## Where runs end

Hintze et al. (2025) report that such loops converge on a few generic motifs,
from clusters of endpoints at 100 iterations. Here no ending is shared across
networks. No object is listed by a fifth of the runs at state 149 in more than
7 of the 16 networks (tree and wall; then table and window in 5). What a
network's runs gain is particular to the network:

| Network | Objects that gain most: share of runs at state 0, at state 149, and prompts reached of 20 |
| --- | --- |
| Flux2Dev + Gemma4 | sky 0.05, 0.33 (11); cloud 0.07, 0.30 (11); lightning 0.00, 0.20 (8); lava 0.00, 0.10 (4) |
| SD35Medium + Gemma4 | background 0.00, 0.17 (7); galaxy 0.00, 0.12 (4); star 0.00, 0.12 (4) |
| SD35Medium + Moondream3 | background 0.03, 0.33 (12) |
| ZImageTurbo + Gemma4 | tree 0.15, 0.33 (10); sky 0.10, 0.30 (8); field 0.00, 0.15 (6) |
| Flux2Klein + Gemma4 | window 0.28, 0.42 (11); cloud 0.05, 0.17 (6) |
| Flux2Klein + Moondream3 | car 0.03, 0.25 (8); wall 0.23, 0.38 (11) |
| Flux2Klein + Qwen25VL | table 0.12, 0.35 (9); bowl 0.00, 0.15 (5) |
| Flux2Klein + JoyCaption | man 0.10, 0.28 (8); woman 0.12, 0.30 (7) |

The follow-up shows the same endings further on. At state 999 a quarter of
SD35Medium + Gemma4's runs list a galaxy and a star, from four of its five
prompts, and a third of SD35Medium + Moondream3's list a background, from
four of five. In Flux2Klein + Moondream3 a fifth to a quarter list men, a
suit, a tie and a car, from three of five. These are the common places of
`drift-and-memory.md` ("A few runs from different prompts arrive at a common
place"), named.

Three things change in the same direction across prompts within a captioner or
a generator:

- **People leave with Gemma4.** The share of runs with anyone present goes
  from 0.42--0.55 at state 0 to 0.23--0.47 at state 149 in its four networks,
  and from 0.60 to 0.10--0.30 at state 999. With JoyCaption it rises by
  0.03--0.07 in all four.
- **Scenes move outdoors with SD35Medium** when the captioner is Moondream3
  or Qwen25VL: of the captions that say, 0.45--0.46 are indoors at state 0 and
  0.12--0.18 at state 149.
- **Moondream3 drops its evaluative words.** It uses one in 0.40--0.57 of first
  captions and 0.07--0.38 at state 149. Gemma4 and JoyCaption use one in every
  caption throughout.

Counted by words alone, the words that gain most over a run are colours and
words of intensity (black, white, red, bright, dramatic, vibrant), in 14--20
of the 20 prompts, and which of them gain follows the captioner
(`caption_words.py`).

## People

The panel has four prompts with people as their subject: a man standing in a
doorway, a woman reading beside a window, a family dinner in a small kitchen
and two friends talking at a cafe. Over the 16 networks that is 128 captions a
state.

| Text state | Anyone present | A man | A woman | Age stated, where anyone is present |
| --- | --- | --- | --- | --- |
| 0 | 1.00 | 0.45 | 0.44 | 0.48 |
| 20 | 0.96 | 0.41 | 0.42 | 0.60 |
| 149 | 0.84 | 0.39 | 0.41 | 0.54 |

Where an age is stated it is a young adult in 0.56 of captions at state 0 and
0.55 at state 149, a child in 0.34 and 0.21, and an older adult in 0.11 and
0.14. Qwen25VL names a man or a woman in about a tenth of these captions, and
Moondream3 states an age in a quarter.

In the follow-up, a man standing in a doorway is 48 captions a state. All 48
have a man at state 0. At state 999, 0.65 have anyone, 0.50 a man and 0.02 a
woman.

So the gender a caption states does not shift within 150 states, and people
outlast the objects around them. Four prompts, two of them naming
a gender, cannot show a direction. A claim would need prompts matched in
everything but the stated gender and age, enough of them to separate the
prompt from the attribute, and the images for skin tone.

<!-- TODO(write-up): recheck every figure against `analysis/caption_content.json`, `analysis/caption_annotation.json` and `analysis/caption_words.json`; add agreement with people's labels once the sheet is labelled -->

## What is still open

- Agreement with people's labels, field by field. Until then the annotator's
  reading of gender and age in particular is unchecked.
- Whether an ending is a place a run stays. The annotations are of single
  states; `waiting-model.md` asks the same of the distances.
- Whether the images show what the captions stop mentioning.
