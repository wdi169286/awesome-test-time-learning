# Results and observation replay

The released observations cover source preparation, evidence reliability, state
reuse, feedback learning and evidence-generator transfer. Replicated summaries
report mean ± sample SD across independent seeds or stream orders. Paired effects
are formed within each replicate before computing SD.

## Released coverage

| Resource | Public coverage | Record |
| --- | --- | --- |
| Literature catalog | 108 references | [Catalog](../data/papers.csv) |
| E5A evolution seeds | 3, with IDs 8201, 8202 and 8203 | [Seed and replay summary](e5a/summary.json) |
| Complete E5A lineages | 24 | [Lineage inventory](../provenance/e5a_completed_lineages.json) |
| E5A reset-learner fits | 1,152 trajectories of 32 steps each | [Replayed fit count](e5a/summary.json) |

The E5A inventory crosses two model families, two reference sources, two feedback
conditions and three evolution seeds. Its 1,368 result units contain 1,152 learner
fits and the associated generator and context evaluations. The
[additional VSR cohort](e5a/cohort7201/) contains two seed-7201 lineages and 448
learner fits under its own protocol. The table above identifies the three-seed
experiment reported here.

## Observations

| Resource | Coverage |
| --- | --- |
| [E1–E4 records](raw/main/) | Sixteen completed jobs across language, vision and robot control |
| [E4 contextual reference](raw/e4_context/) | 768 predictions using stored multimodal examples |
| [Robot records](raw/main/robot_00_main_v3/) | 768 adaptation and 900 evaluation episodes across two tasks |
| [Support reliability](reliability/) | AG News and VSR, three seeds, eight episodes per model |
| [E5A generator transfer](e5a/) | 24 lineages across two models, two reference sources and two feedback conditions |
| [Shared raw records](raw/registered/) | 240 reliability units and 1,368 E5A units, with gold-query probabilities |
| [Published measurements](source_reported.csv) | 50 score pairs from 13 directly consulted source papers |
| [Displayed source comparisons](../review/source_result_selection.csv) | 30 comparisons mapped to original methods and direct extraction sources |

## E1–E4 paired effects

Effects are percentage points. E1 uses source-training seeds, E2 uses adapter or
augmentation seeds, E3 uses five stream orders, and E4 uses adapter or search
seeds. Robot memory-read interventions use 50 paired starts per task.

| Study | Setting | Comparison | Mean ± SD |
| --- | --- | --- | ---: |
| E1 | Held-out relations | Preparation × update interaction | +9.35 ± 0.33 |
| E2 language | Qwen3-1.7B | Contextual update − frozen ICL | +0.00 ± 2.73 |
| E2 language | Qwen3-0.6B | Contextual update − frozen ICL | -2.01 ± 0.94 |
| E2 visual | Pet · ViT-B/32 · erased adaptation, intact query | TPT − frozen query | -6.27 ± 0.46 |
| E2 visual | Pet · RN50 · erased adaptation, intact query | TPT − frozen query | -6.00 ± 0.69 |
| E3 | TDA · collection change · ABBA phase 1 · current probe | Retain − reset | -2.80 ± 0.84 |
| E4 language | Fresh queries · verified feedback | Updated − frozen single | -3.12 ± 0.00 |
| E4 language | Fresh queries · verified feedback | Updated − logit memory | +2.34 ± 3.58 |
| E4 language | Shifted queries · verified feedback | Updated − frozen single | +10.94 ± 1.35 |
| E4 language | Shifted queries · verified feedback | Updated − logit memory | +14.58 ± 3.93 |
| E4 visual | Fresh queries · verified feedback | Updated − frozen single | +18.49 ± 3.52 |
| E4 visual | Fresh queries · verified feedback | Updated − logit memory | +2.34 ± 3.58 |
| E4 visual | Shifted queries · verified feedback | Updated − frozen single | +20.31 ± 4.13 |
| E4 visual | Shifted queries · verified feedback | Updated − logit memory | +7.55 ± 4.30 |
| E4 robot | VideoUnmaskSwap | Residual update − base policy | -2.67 ± 3.06 |
| E4 robot | VideoUnmaskSwap | Residual update − frozen-centered search | +3.33 ± 3.06 |
| E4 robot | PickHighlight | Residual update − base policy | -1.33 ± 5.03 |
| E4 robot | PickHighlight | Residual update − frozen-centered search | -4.00 ± 4.00 |
| E4 visual | Fresh queries · verified feedback | Updated − frozen context | +4.69 ± 3.58 |
| E4 visual | Shifted queries · verified feedback | Updated − frozen context | +14.84 ± 6.39 |

In the constrained-answer language experiment, agreement and verifier updates
select A on all 128 fresh queries under each of the three seeds, giving
31/128 = 24.22% accuracy. Agreement also selects A on every shifted query, where
44/128 = 34.38% equals the frequency of A. Different training trajectories and
answer probabilities reach the same discrete endpoint. The
[feedback diagnostic](feedback/diagnostic.json) records answer distributions,
gold-label counts, probability losses and training-trace fingerprints.
The visual gains and language constant-answer endpoint connect useful feedback
learning to reliable evaluation and updates that maintain task-discriminating predictions.

## Support reliability

Qwen3-4B classifies AG News into four classes. Qwen2.5-VL-3B judges VSR
image–caption pairs. Context and Update+context receive the same 16 supports;
the latter fits one rank-8 adapter for 32 steps. Each seed averages eight fixed
episodes of 32 held-out queries.

[All estimates](reliability/estimates.csv) include frozen, context, retrieval,
parameter-only and combined readouts. The [NLL decomposition](reliability/nll_diagnostic.json)
checks all 50,688 saved query observations against true labels and the declared
answer-token probabilities. In the permuted AG News condition, 95 predictions
remain wrong and account for -1.522 of the -1.396 total mean NLL change. Across
768 paired predictions, 121 correct answers become errors and 26 errors are
corrected. Probability loss and class decisions capture different effects of the update.

## E5A evidence-generator transfer

The models are Qwen3-4B and Qwen2.5-VL-3B. Seeds 8201–8203 cross current/initial
reference generation with verified/corrupted source feedback. Each lineage
uses 512 source examples, 128 generator updates and four transfer episodes per
query group. Every reset learner has 16 labeled supports, 32 held-out queries
and one 32-step training trajectory. Each of the 1,152 fits is evaluated at
initialization and after 8 and 32 updates, giving 3,456 learner-checkpoint
evaluations. The table reports the 32-step, cleared-history endpoint.

| Model | Reference | Feedback | Queries | Initial-label learner | Evolved-label learner | Generator effect |
| --- | --- | --- | --- | ---: | ---: | ---: |
| LLM | Current | Verified | Same | 82.29 ± 0.90 | 83.59 ± 1.56 | +1.30 ± 0.90 |
| LLM | Initial | Verified | Same | 82.81 ± 0.00 | 82.81 ± 0.00 | +0.00 ± 0.00 |
| LLM | Current | Verified | New | 64.84 ± 1.35 | 62.24 ± 4.77 | -2.60 ± 5.20 |
| LLM | Initial | Verified | New | 64.84 ± 1.35 | 63.80 ± 1.63 | -1.04 ± 1.80 |
| LLM | Current | Corrupted | Same | 82.81 ± 0.00 | 84.38 ± 0.78 | +1.56 ± 0.78 |
| LLM | Initial | Corrupted | Same | 82.81 ± 0.00 | 83.07 ± 0.90 | +0.26 ± 0.90 |
| LLM | Current | Corrupted | New | 64.84 ± 1.35 | 64.32 ± 1.19 | -0.52 ± 0.90 |
| LLM | Initial | Corrupted | New | 64.84 ± 1.35 | 62.24 ± 1.19 | -2.60 ± 2.39 |
| VLM | Current | Verified | Same | 78.12 ± 0.78 | 78.39 ± 3.25 | +0.26 ± 3.16 |
| VLM | Initial | Verified | Same | 78.12 ± 0.78 | 78.91 ± 2.07 | +0.78 ± 1.56 |
| VLM | Current | Verified | New | 75.00 ± 0.78 | 78.39 ± 0.90 | +3.39 ± 1.63 |
| VLM | Initial | Verified | New | 75.00 ± 0.78 | 77.86 ± 0.90 | +2.86 ± 1.19 |
| VLM | Current | Corrupted | Same | 78.12 ± 0.78 | 80.21 ± 3.25 | +2.08 ± 2.74 |
| VLM | Initial | Corrupted | Same | 78.12 ± 0.78 | 82.03 ± 0.78 | +3.91 ± 1.35 |
| VLM | Current | Corrupted | New | 75.00 ± 0.78 | 77.60 ± 0.45 | +2.60 ± 0.90 |
| VLM | Initial | Corrupted | New | 75.00 ± 0.78 | 78.39 ± 0.90 | +3.39 ± 1.19 |

Verified current-reference evolution improves learner accuracy on new visual
relations by 3.39 ± 1.63 points. Its support-label accuracy is 86.98 ± 3.25%,
compared with 89.06% for the initial generator. This connects generated
supervision to its downstream training utility. Current-reference proposals
add 0.52 ± 0.90 points over initial-reference evolution. Shared source history
adds 7.03 ± 3.58 points on TREC. These comparisons evaluate generator evolution,
reference generation and history access separately.

[Complete estimates](e5a/estimates.csv) contain all 3,168 accuracy/NLL cells,
including learning curves and paired history/reference effects.
[Displayed endpoint cells](e5a/table_cells.json) map the reported means and SDs
to those estimates. The [registered inventory](../provenance/registered_results.json)
records counts and protocol fingerprints. An [additional VSR cohort](e5a/cohort7201/)
retains the two seed-7201 lineages under its own protocol.

## Recompute

```sh
python -m pip install -r requirements-replay.txt
python scripts/validate_repository.py
python scripts/replay_results.py
python scripts/replay_reliability.py
python scripts/replay_e5a.py
python scripts/diagnose_feedback.py
```

Replay uses completed observations on CPU. Model revisions, dataset revisions,
cohorts, code bindings and learning budgets are retained with the records.
[Experiment settings](../experiments/README.md) connect each study to its
implementation and external assets.
