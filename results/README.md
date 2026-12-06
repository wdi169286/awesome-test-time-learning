# Experimental results

E1–E4 results comprise 16 completed jobs, 20 principal paired contrasts and
768 frozen-context predictions. E5A records contain two completed visual
producer lineages under seed 7201, one per feedback condition.

| Material | Contents |
| --- | --- |
| [Principal effects](principal_effects.csv) | Machine-readable paired differences and 95% intervals |
| [E1–E4 observations](raw/main/) | Per-query or per-episode records, configurations and model bindings |
| [Full E1–E4 analysis](analyses/analysis/) | Absolute endpoints, grouped comparisons and cost records |
| [E4 contextual reference](raw/e4_context/) | Six complete units with 768 predictions |
| [Robot records](raw/main/robot_00_main_v3/) | 768 adaptation and 900 evaluation episodes across two tasks |
| [E5A observations](raw/e5a_vision/) | 482 complete units, including 448 student-transfer fits |
| [E5A summaries](e5a/) | Per-lineage endpoints and producer-by-student learning curves |
| [Source measurements](source_reported.csv) | 50 published-result extractions with original metrics and locators |

## E1–E4 paired effects

Differences and intervals are in percentage points. E1 is a paired interaction.
E3 resamples five stream orders and paired probe identities. Other rows use
three source, update or search seeds with matched queries or episode starts.
Robot intervals are conditional on the two fixed tasks and one base checkpoint.

| Study | Setting | Comparison | Difference | 95% interval |
| --- | --- | --- | ---: | ---: |
| E1 | Held-out relations | Preparation × update interaction | +9.35 | [+7.08, +11.68] |
| E2 language | Qwen3-1.7B | Contextual update − frozen ICL | +0.00 | [-5.97, +5.21] |
| E2 language | Qwen3-0.6B | Contextual update − frozen ICL | -2.01 | [-5.76, +1.88] |
| E2 visual | Pet · ViT-B/32 · erased adaptation, intact query | TPT − frozen query | -6.27 | [-9.00, -3.33] |
| E2 visual | Pet · RN50 · erased adaptation, intact query | TPT − frozen query | -6.00 | [-9.00, -3.20] |
| E3 | TDA · collection change · ABBA phase 1 · current probe | Retain − reset | -2.80 | [-5.10, -0.70] |
| E4 language | Fresh queries · verified feedback | Updated − frozen single | -3.12 | [-13.28, +7.03] |
| E4 language | Fresh queries · verified feedback | Updated − logit memory | +2.34 | [-6.77, +11.72] |
| E4 language | Shifted queries · verified feedback | Updated − frozen single | +10.94 | [-1.56, +24.22] |
| E4 language | Shifted queries · verified feedback | Updated − logit memory | +14.58 | [+2.60, +26.56] |
| E4 visual | Fresh queries · verified feedback | Updated − frozen single | +18.49 | [+10.94, +26.56] |
| E4 visual | Fresh queries · verified feedback | Updated − logit memory | +2.34 | [-6.77, +11.98] |
| E4 visual | Shifted queries · verified feedback | Updated − frozen single | +20.31 | [+13.28, +28.91] |
| E4 visual | Shifted queries · verified feedback | Updated − logit memory | +7.55 | [-3.39, +18.49] |
| E4 robot | VideoUnmaskSwap | Residual update − base policy | -2.67 | [-12.00, +6.67] |
| E4 robot | VideoUnmaskSwap | Residual update − frozen-centered search | +3.33 | [-4.00, +11.33] |
| E4 robot | PickHighlight | Residual update − base policy | -1.33 | [-13.33, +8.67] |
| E4 robot | PickHighlight | Residual update − frozen-centered search | -4.00 | [-14.00, +6.67] |
| E4 visual | Fresh queries · verified feedback | Updated − frozen context | +4.69 | [-5.47, +15.62] |
| E4 visual | Shifted queries · verified feedback | Updated − frozen context | +14.84 | [+4.95, +25.00] |

## E5A producer transfer

The visual learner is Qwen2.5-VL-3B. Each producer supplies labels to a common
reset student with 32 update steps. P0 and P128 denote the initial producer
and the producer after 128 evolution steps. Each row averages eight transfer
episodes within seed 7201. Accuracy and differences are percentage points.
The complete three-seed design is specified in the
[protocol](../experiments/protocols/e5a_vision_selected.json).

| Feedback | Query family | Source history | Frozen | P0 student | P128 student | P128 − P0 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Verified | Same family | Cleared | 78.52 | 79.69 | 81.64 | +1.95 |
| Verified | Same family | Shared | 78.52 | 79.69 | 80.08 | +0.39 |
| Verified | New family | Cleared | 80.47 | 78.12 | 82.03 | +3.91 |
| Verified | New family | Shared | 80.47 | 78.12 | 81.25 | +3.12 |
| Corrupted | Same family | Cleared | 78.52 | 80.08 | 76.17 | -3.91 |
| Corrupted | Same family | Shared | 78.52 | 79.69 | 77.34 | -2.34 |
| Corrupted | New family | Cleared | 80.47 | 78.12 | 73.83 | -4.30 |
| Corrupted | New family | Shared | 80.47 | 78.12 | 80.08 | +1.95 |

[Per-lineage endpoints](e5a/lineage_summary.csv) include the paired frozen-context
reference. [Learning curves](e5a/learning_curves.csv) retain all five producer
checkpoints and all five student checkpoints under both history conditions.
Original source-admission measurements are in [the admission records](admission/).

## Recompute

```sh
python -m pip install -r requirements-replay.txt
python scripts/validate_repository.py
python scripts/replay_results.py
python scripts/replay_e5a.py
```

The scripts verify immutable result units and regenerate the quantitative
summaries from observations. [Experiment settings](../experiments/README.md)
link each study to its code, protocol, external assets and evaluation units.
