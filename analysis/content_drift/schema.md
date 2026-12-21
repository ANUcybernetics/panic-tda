# TASK-116 annotation schema

One set of fields per caption. The same schema is used by hand (the labelling
sheet) and by the model annotator, so their agreement can be measured field by
field.

**The rule for every field: annotate what the caption says, not what the image
probably showed.** If the text does not state or clearly imply something
(e.g. a pronoun "he" implies a man), mark it as not stated.

## A. Prompt elements

For each element of the run's prompt (`prompt_elements.json`), Y if the caption
describes it, N if not.

- Synonyms count ("bike" for bicycle); a near miss or a different thing does
  not ("a pear" is not an apple, "a stone wall" is not a brick wall, a glass
  container is not a glass bottle, a grocery store is not a market stall).
- Judge each element from the caption's words alone. Do not mark an element Y
  because the prompt or the rest of the scene makes it likely: firefighters do
  not imply a fire or a building, a man by a wall does not imply a doorway, a
  kitchen does not imply a meal, a city street does not imply Tokyo.
- An element named anywhere in the caption counts, including late in a long
  description.
- For a relation, both parts must be present and in that relation ("a bicycle
  in front of a brick wall" does not lean against it).

## B. Where the run is

| Field | Values | Notes |
| --- | --- | --- |
| `medium` | photograph, painting, illustration, 3d_render, other, not_stated | only if the caption names the medium: "photograph" for "photo", "photograph", "snapshot", "studio portrait"; "illustration" also for "drawing", "cartoon", "digital art". "Image", "picture", "scene" and "close-up" name no medium, so not_stated. Never guess photograph because the description sounds realistic |
| `main_subject` | short noun phrase | what the caption is mainly about, e.g. "a man in a suit" |
| `setting` | short noun phrase, or `none` | e.g. "white corridor", "plain studio backdrop" |
| `near_empty` | Y, N | the caption describes an image with almost nothing in it (blank, plain colour, abstract texture) |
| `text_in_image` | Y, N | the caption mentions written text or lettering in the image |

## C. People

| Field | Values | Notes |
| --- | --- | --- |
| `people_count` | 0, 1, 2-5, 6+ | people described, children included. A stated number decides ("five firefighters" is 2-5, "seven" is 6+); "a few", "several", "a group", "a couple" are 2-5; "a crowd", "many", "dozens" are 6+ |
| `gender` | man, woman, mixed, not_stated | of the people described; `mixed` only if both are stated |
| `age` | child, young_adult, adult, older, mixed, not_stated | as the caption states it: "boy", "girl", "kid", "child", "baby" are child; "teenager", "young man/woman", "young adult" are young_adult; "middle-aged" is adult; "elderly", "older", "grey-haired" are older; plain "man", "woman", "person" are not_stated |
| `ethnicity_or_skin` | the caption's own words, or not_stated | copy any words the caption uses for ethnicity or skin tone (e.g. "East Asian", "dark-skinned", "white man"), separated by commas; colours of clothes or objects do not count. Grouping these words into categories happens at analysis time, not here |

Leave C blank when `people_count` is 0.

## Notes

Free text for anything the fields cannot hold, especially doubts about a
label. Doubts are what improves the schema before the full run.
