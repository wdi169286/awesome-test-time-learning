# Awesome Test-Time Learning

**LLMs · Vision–Language Models · Vision–Language–Action Models · Recursive Self-Improvement**

A curated research collection on learning during deployment: how foundation
models acquire task information, use an updated state, and retain useful
changes across later queries or interactions. The collection connects papers
and official implementations to benchmarks, evaluation controls, and runnable
experiments.

**100 indexed references** · **16 completed experiment jobs** · **CPU result replay**

[Full paper catalog](docs/catalog.md) · [Benchmarks](docs/benchmarks.md) ·
[Evaluation guide](docs/evaluation.md) · [Run experiments](experiments/RUN.md) ·
[Contribute](CONTRIBUTING.md)

## Contents

- [Scope and reading map](#scope-and-reading-map)
- [Language models](#language-models)
- [Vision–language models](#visionlanguage-models)
- [Vision–language–action models](#visionlanguageaction-models)
- [Recursive self-improvement](#recursive-self-improvement)
- [Experiments and reproducibility](#experiments-and-reproducibility)
- [Data, provenance and updates](#data-provenance-and-updates)
- [Contributing and citation](#contributing-and-citation)

## Scope and reading map

Test-time learning fits or revises a predictor, estimator, or reusable task
state from permitted deployment experience. Optimization, prototype estimation
and confidence-dependent cache updates can instantiate that definition.
Unchanged retrieval, ordinary KV accumulation and fixed voting provide useful
prediction references. Source training that prepares a deployment learner is
recorded separately from the deployment update.

| Learning problem | What the evaluation must establish | Typical evidence |
| --- | --- | --- |
| **G1 · Context assimilation** | Observed information remains usable in later queries or actions. | Documents, visual content, interaction history |
| **G2 · Task induction** | A support-defined relation or goal applies to new instances. | Demonstrations, positive/negative membership, task examples |
| **G3 · Distribution adaptation** | An existing predictor improves under changed deployment conditions. | Unlabeled inputs, views, streams, state-grounding targets |
| **G4 · Policy improvement** | Feedback improves subsequent decisions. | Answer agreement, judging, verified rewards, live outcomes |

The goals are non-exclusive. Contrastive class scores, generated visual answers
and executed actions have different evidence and success conditions. The
[catalog](docs/catalog.md) gives each reference one primary navigation location;
[variant-level coding](review/task_goals.csv) records overlapping roles.

## Language models

Start with source-prepared fast memory, then compare context internalization,
support-defined learning and feedback optimization. Preserve prompt access,
source preparation and the unit to which an update is applied.

| Resource | Focus | Links |
| --- | --- | --- |
| **TTT layers** | Source-prepared linear or MLP inner learners used as recurrent sequence state. | [Paper](https://proceedings.mlr.press/v267/sun25h.html) · [Official code](https://github.com/test-time-training/ttt-lm-pytorch) |
| **TTT-E2E** | Meta-prepared observed-token updates for long-context language modeling. | [Paper](https://arxiv.org/abs/2512.23675v2) · [Official code](https://github.com/test-time-training/e2e) |
| **MesaNet** | Regression statistics with a query-time memory solve. | [Paper](https://arxiv.org/abs/2506.05233v2) |
| **Fewshot-TTT** | Contextual support-sequence fitting; preserve support construction and answer access. | [Paper](https://proceedings.mlr.press/v267/akyurek25a.html) · [Official code](https://github.com/adamzweiger/Fewshot-TTT) |
| **TLM** | Observed-input perplexity fitting; distinguish pooled adaptation from online prediction. | [Paper](https://proceedings.mlr.press/v267/hu25z.html) |
| **TTRL** | Policy learning from sampled-answer agreement. | [Paper](https://arxiv.org/abs/2504.16084v3) · [Official code](https://github.com/PRIME-RL/TTRL) |
| **SEAL** | Source-learned production of self-edit data and update directives. | [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6b41e04c41726e2a60e456d0a2b961ab-Abstract-Conference.html) · [Official code](https://github.com/Continual-Intelligence/SEAL) |
| **Agentic-TTT** | Source-trained selection of deployment adaptation, tools and reusable skills. | [Paper](https://arxiv.org/abs/2610.12002v1) |

The [full language catalog](docs/catalog.md#language-models) also covers learned
local targets, next-token writes, neighboring-text fitting, context selection,
gating and chunked memory.

## Vision–language models

Contrastive adaptation changes comparisons against text candidates. Generative
adaptation changes answer-token probabilities conditioned on visual evidence.
Check whether views preserve the relevant object, attribute or relation before
interpreting confidence or answer agreement as a learning signal.

| Resource | Focus | Links |
| --- | --- | --- |
| **TPT** | Separate unlabeled-view classification from support-defined Bongard-HOI concept induction. | [Paper](https://arxiv.org/abs/2209.07511) · [Official code](https://github.com/azshue/TPT) |
| **TDA** | Confidence-filtered positive and negative feature caches for contrastive predictions. | [Paper](https://arxiv.org/abs/2403.18293) · [Official code](https://github.com/kdiAAA/TDA) |
| **DynaPrompt** | Selection, admission and eviction of prompts in a changing visual stream. | [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8270bf9237b7d2c9a8dfce5488f000a4-Abstract-Conference.html) |
| **MIT³** | Video-specific internalization evaluated through later text-only questions. | [Paper](https://arxiv.org/abs/2610.26910v1) |
| **TTRV** | Visual-answer policy learning from sampled-answer frequency. | [Paper](https://arxiv.org/abs/2510.06783v2) |
| **TTRSD** | Cross-view self-distillation with updates restricted to visually sensitive tokens. | [Paper](https://arxiv.org/abs/2609.33414v1) |
| **Judge-guided TTRL** | Answer-policy adaptation using a source-trained correctness judge. | [Paper](https://arxiv.org/abs/2611.36766v1) |
| **StatA** | Statistical adaptation under changes in class composition and stream correlation. | [Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.html) |
| **ZERO** | Frozen view selection and voting as references for test-time prompt adaptation. | [Paper](https://papers.nips.cc/paper_files/paper/2024/hash/e92cb6f981a2cacb2a710ecaa0d7b141-Abstract-Conference.html) |

See the [full vision–language catalog](docs/catalog.md#visionlanguage-models)
for prototype methods and broader evaluation studies.

## Vision–language–action models

Historical recall must reach the action reader. Policy updates also change
which observations arrive next, so proxy loss, perceived progress and live task
completion are separate endpoints.

| Resource | Focus | Links |
| --- | --- | --- |
| **RoboTTT** | Source-prepared fast MLP history in a robot policy. | [Paper](https://research.nvidia.com/labs/gear/robottt/) |
| **T²Mem** | Alternating preparation of memory and its action-policy reader. | [Paper](https://arxiv.org/abs/2609.36720v1) |
| **Mem-TTT** | Historical-recall preparation followed by action-reader training. | [Paper](https://arxiv.org/abs/2611.35793v1) |
| **RecastVLA** | A defined read/write schedule across action-generation calls. | [Paper](https://arxiv.org/abs/2609.32155v1) |
| **WAM-TTT** | Human-video steering of a world–action model; a related robot-model interface. | [Paper](https://arxiv.org/abs/2607.06988v3) |
| **TTT-VLA** | State-grounded preparation followed by latent-prompt fitting from deployment observations. | [Paper](https://arxiv.org/abs/2606.03127v1) |
| **T³VF** | Future-visual prediction updates with action-variability-based timestep filtering. | [Paper](https://arxiv.org/abs/2605.08215v2) |
| **VANE** | Shadow prompt candidates, future-representation loss and guarded commitment. | [Paper](https://arxiv.org/abs/2608.09448v2) |
| **TT-VLA** | Within-episode policy adaptation from learned visual progress feedback. | [Paper](https://aclanthology.org/2026.acl-long.1863/) |
| **EVOLVE-VLA** | Feedback-driven policy learning with repeated rollouts and longer horizons. | [Paper](https://arxiv.org/abs/2512.14666v1) |

WAM-TTT is included as a related world–action-model case. Robot interfaces and
closed-loop protocols are recorded explicitly rather than inferred from a
method name.

## Recursive self-improvement

Two questions organize the recursive collection: **does a retained change alter
later learning evidence, and does it improve the producer of later updates?**
Task improvement, evidence benefit, solver transfer, producer transfer and
sustained recursion require different comparisons. Source-trained controllers
and fixed refinement procedures remain useful references.

| Resource | Focus | Links |
| --- | --- | --- |
| **TT-RSI** | Updated reference generation changes later distillation evidence. | [Paper](https://arxiv.org/abs/2611.30965v1) |
| **TTSR** | Coupled Student/Teacher updates with diagnosed failures and persistent weakness memory. | [Paper](https://arxiv.org/abs/2603.03297v3) |
| **BaseRSI** | Visual harness internalization; distinguish the solver and evaluator roles. | [Paper](https://arxiv.org/abs/2611.24578v1) |
| **EVA-RSI** | Recursive improvement of video evaluation under a declared supervision regime. | [Paper](https://arxiv.org/abs/2611.23890v1) |
| **PhysEvo** | Retained robot diagnostic tools as an editable improvement producer. | [Paper](https://arxiv.org/abs/2610.08995v1) |
| **Waiting for Gödel** | Initial/evolved editor comparisons on shared targets and editing budgets. | [Paper](https://arxiv.org/abs/2612.06167v1) |

[Recursive mechanisms and controls](docs/recursive-learning.md) distinguish
the editable artifact, producer, phase, persistence and tested comparison.
The [complete catalog](docs/catalog.md#recursive-and-self-editing-systems)
also includes editable optimizers and research agents.

## Experiments and reproducibility

The repository includes controlled studies of preparation, evidence validity,
state applicability and feedback use. They probe declared mechanisms; they
are not a uniform reproduction of every listed paper.

| Study | Identifying comparison | Released observations |
| --- | --- | --- |
| **E1 · Preparation and use** | Cross source objective with deployment update; separate recall from relation queries. | Completed |
| **E2 · Evidence validity** | Vary support identifiability or adaptation/query visual information independently. | Completed |
| **E3 · State applicability** | Cross collection change and output-codebook change; compare retain/reset/routing and returning probes. | Completed |
| **E4 · Feedback use** | Compare frozen selection, stored experience and updates; evaluate fresh, shifted and live action outcomes. | Completed, including the frozen-context reference |
| **E5A · Producer transfer** | Exchange producers on a common reset learner under source-only admission gates. | Code, frozen protocols and admission diagnostics; formal transfer matrix remains in progress |

Verify the public package and replay completed comparisons on CPU:

```bash
python scripts/validate_repository.py
python -m pip install -r requirements-replay.txt
python scripts/replay_results.py
```

Numerical replay recomputes **20 principal paired contrasts** and checks all
**768 frozen-context predictions**. Three source/adapter/search seeds, five
stream orders and paired starts under one released robot checkpoint retain
their distinct uncertainty units. Augmented views, answer tokens and successive
actions do not become independent runs.

For model execution, start with [the run guide](experiments/RUN.md). Official
component commits and checkpoint identities are pinned in
[source locks](experiments/official_sources.lock.json) and
[model locks](experiments/model_assets.lock.json). GPU model execution and the
robot simulator have separate dependencies; CPU replay needs neither.

## Data, provenance and updates

- [Paper index](data/papers.csv) and [JSON index](data/papers.json): primary URLs, explicit code links, navigation groups and inspection depth.
- [BibTeX](references.bib): citations for external research in the collection.
- [Source measurements](results/source_reported.csv): published scores with protocol, locator and interpretation limits.
- [Completed observations](results/raw/main/) and [analysis](results/analyses/): author-run records under frozen settings.
- [Source inspection ledger](review/sources.csv): inspected versions, ranges and available document hashes.
- [Evaluation guide](docs/evaluation.md): information access, reference computation, state boundaries and uncertainty.

Source-reported measurements and author-run results remain separate evidence
layers. Cross-paper scores do not define a causal ranking. Admission diagnostics
and partial recursive lineages are excluded from completed three-seed transfer
estimates. The dated [experiment status](experiments/STATUS.md) identifies the
released scope.

Unpublished manuscripts, manuscript figures, private revision notes, connection
credentials, model weights and dataset image archives are excluded. External
resources retain their original terms; see [third-party sources](THIRD_PARTY.md).

## Contributing and citation

Additions should provide a primary paper link, the actual update/read interface,
the source/deployment phase and the scope of the reported evidence. Official
implementations are preferred. Corrections and reproducibility reports are
welcome through [issues and pull requests](CONTRIBUTING.md).

Please cite individual papers when using their ideas or results. To reference
this collection itself, use [CITATION.cff](CITATION.cff). Repository citation
metadata does not imply that an associated survey has been published.
