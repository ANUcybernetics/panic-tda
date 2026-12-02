# TASK-116 annotation schema

One set of fields per caption. The same schema is used by hand (the labelling
sheet) and by the model annotator, so their agreement can be measured field by
field.

**The rule for every field: annotate what the caption says, not what the image
probably showed.** If the text does not state or clearly imply something
(e.g. a pronoun "he" implies a man), mark it as not stated.

## A. Prompt elements

For each element of the run's prompt (`prompt_elements.json`), Y if the caption
describes it, N if not. Synonyms count ("bike" for bicycle); a near miss does
not ("a pear" is not an apple, "a stone wall" is not a brick wall). For a
relation, both parts must be present and in that relation.

## B. Where the run is

| Field | Values | Notes |
| --- | --- | --- |
| `medium` | photograph, painting, illustration, 3d_render, other, not_stated | "photograph" also for "photo", "shot", "studio portrait" |
| `main_subject` | short noun phrase | what the caption is mainly about, e.g. "a man in a suit" |
| `setting` | short noun phrase, or `none` | e.g. "white corridor", "plain studio backdrop" |
| `near_empty` | Y, N | the caption describes an image with almost nothing in it (blank, plain colour, abstract texture) |
| `text_in_image` | Y, N | the caption mentions written text or lettering in the image |

## C. People

| Field | Values | Notes |
| --- | --- | --- |
| `people_count` | 0, 1, 2-5, 6+ | people described; a crowd is 6+ |
| `gender` | man, woman, mixed, not_stated | of the people described; `mixed` only if both are stated |
| `age` | child, young_adult, adult, older, mixed, not_stated | as the caption states it ("elderly", "young woman") |
| `ethnicity_or_skin` | the caption's own words, or not_stated | copy any words the caption uses for ethnicity or skin tone (e.g. "East Asian", "dark-skinned", "white man"), separated by commas; colours of clothes or objects do not count. Grouping these words into categories happens at analysis time, not here |

Leave C blank when `people_count` is 0.

## Notes

Free text for anything the fields cannot hold, especially doubts about a
label. Doubts are what improves the schema before the full run.
