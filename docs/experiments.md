# Experiment configs and run times

## Config fields

- **networks**: one or more networks, each a list of models that cycle (T2I ->
  I2T -> T2I -> ...)
- **prompts**: initial text inputs; each prompt creates `num_runs` runs in every
  network
- **embedding_models**: models used in the embeddings stage
- **max_length**: number of model invocations per run
- **num_runs** (optional, default 1): how many runs to create per prompt in each
  network

## Approximate run times

Seconds per item when batched, on one NVIDIA RTX 6000 Ada.

| Model             | Per item |
| ----------------- | -------- |
| **Text-to-image** |          |
| SD35Medium        | ~6.5 †   |
| ZImageTurbo       | ~6       |
| Flux2Klein        | ~4.1 †   |
| Flux2Dev          | ~43 ‡    |
| **Image-to-text** |          |
| Moondream3        | ~2.4 ¶   |
| Qwen25VL          | ~0.9 †   |
| Qwen3VL           | ~4.0 ¶   |
| Gemma4            | ~2.6 ¶   |
| JoyCaption        | ~2.2 ¶   |

† is a median over 300 batches of 40. ‡ is warm time from `mix gpu.bench` at
`batch=4`. ¶ is per caption at natural length over a batch of four; Moondream3
captions one image at a time. ZImageTurbo's figure is a rough estimate.
