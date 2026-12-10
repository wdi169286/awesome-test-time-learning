# Awesome Test-Time Learning

**Language models · Vision–language models · Vision–language–action models · Recursive self-improvement**

Papers, official implementations, benchmarks and controlled experiments on
learning during deployment. The collection follows how models acquire task
information, use an updated state and carry useful changes into later queries
or interactions.

**108 references** · **E1–E5A code and observations** · **Three-seed generator transfer**

[Snapshot v0.3.1](https://github.com/wdi169286/awesome-test-time-learning/tree/v0.3.1)
contains 24 complete E5A lineages and 1,152 reset-learner fits of 32 steps each.
[Released coverage](results/README.md#released-coverage) links these counts to
the catalog, seed inventory and replayed observations.

## Start here

| Resource | Contents |
| --- | --- |
| [Paper catalog](docs/catalog.md) | Literature organized by model interface, with primary sources and official code |
| [Review methods](review/README.md) | Search vocabulary, selection rules, source versions and evidence records |
| [Benchmarks](docs/benchmarks.md) | Tasks, adaptation access and evaluation units |
| [Experiments](experiments/README.md) | E1–E5A designs, code, frozen settings and external assets |
| [Results](results/README.md) | Quantitative summaries linked to complete observations and CPU replay |
| [Evaluation guide](docs/evaluation.md) | Information access, references, state boundaries and uncertainty |
| [Recursive learning](docs/recursive-learning.md) | Recursive evidence generation, learning mechanisms and transfer tests |

## Learning problems

| Goal | Learning outcome | Typical evidence |
| --- | --- | --- |
| G1 · Context assimilation | Use observed content in later queries or actions | Documents, visual content, interaction history |
| G2 · Task induction | Apply a support-defined relation or goal to new instances | Demonstrations, positive/negative membership, task examples |
| G3 · Distribution adaptation | Improve an existing predictor under changed conditions | Unlabeled inputs, views, streams, state-grounding targets |
| G4 · Policy improvement | Improve subsequent decisions using feedback | Answer agreement, judging, verified rewards, live outcomes |

Each paper has one primary catalog location. [Method-variant records](review/task_goals.csv)
capture overlapping learning goals, evidence access and prediction use.

## Language models

Start with source-prepared fast memory, then compare context internalization,
support-defined learning and feedback optimization. Preserve prompt access,
source preparation and the unit to which an update is applied.

| Resource | Focus | Links |
| --- | --- | --- |
| **TTT layers** | Source-prepared linear or MLP inner learners used as recurrent sequence state. | [Paper](https://proceedings.mlr.press/v267/sun25h.html) · [Official code](https://github.com/test-time-training/ttt-lm-pytorch) |
| **TTT-E2E** | Meta-prepared observed-token updates for long-context language modeling. | [Paper](https://arxiv.org/abs/2512.23675v2) · [Official code](https://github.com/test-time-training/e2e) |
| **MesaNet** | Regression statistics with a query-time memory solve. | [Paper](https://arxiv.org/abs/2506.05233v2) |
| **Fewshot-TTT** | Contextual support-sequence fitting. Preserve support construction and answer access. | [Paper](https://proceedings.mlr.press/v267/akyurek25a.html) · [Official code](https://github.com/adamzweiger/Fewshot-TTT) |
| **TLM** | Observed-input perplexity fitting. | [Paper](https://proceedings.mlr.press/v267/hu25z.html) |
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
| **WAM-TTT** | Human-video steering of a world–action model, a related robot-model interface. | [Paper](https://arxiv.org/abs/2607.06988v3) |
| **TTT-VLA** | State-grounded preparation followed by latent-prompt fitting from deployment observations. | [Paper](https://arxiv.org/abs/2606.03127v1) |
| **T³VF** | Future-visual prediction updates with action-variability-based timestep filtering. | [Paper](https://arxiv.org/abs/2605.08215v2) |
| **VANE** | Shadow prompt candidates, future-representation loss and guarded commitment. | [Paper](https://arxiv.org/abs/2608.09448v2) |
| **TT-VLA** | Within-episode policy adaptation from learned visual progress feedback. | [Paper](https://aclanthology.org/2026.acl-long.1863/) |
| **EVOLVE-VLA** | Feedback-driven policy learning with repeated rollouts and longer horizons. | [Paper](https://arxiv.org/abs/2512.14666v1) |

## Recursive self-improvement

Recursive learning examines how updated models generate later learning evidence
and how the mechanisms responsible for future updates evolve.
Task improvement, evidence benefit, solver transfer, learning-mechanism transfer and
sustained recursion require different comparisons. Source-trained controllers
and fixed refinement procedures remain useful references.

| Resource | Focus | Links |
| --- | --- | --- |
| **TT-RSI** | Updated reference generation changes later distillation evidence. | [Paper](https://arxiv.org/abs/2611.30965v1) |
| **TTSR** | Coupled Student/Teacher updates with diagnosed failures and persistent weakness memory. | [Paper](https://arxiv.org/abs/2603.03297v3) |
| **BaseRSI** | Visual harness internalization. Distinct solver and evaluator roles. | [Paper](https://arxiv.org/abs/2611.24578v1) |
| **EVA-RSI** | Recursive improvement of video evaluation under a declared supervision regime. | [Paper](https://arxiv.org/abs/2611.23890v1) |
| **PhysEvo** | Retained robot diagnostic tools as an editable improvement producer. | [Paper](https://arxiv.org/abs/2610.08995v1) |
| **Waiting for Gödel** | Initial/evolved editor comparisons on shared targets and editing budgets. | [Paper](https://arxiv.org/abs/2612.06167v1) |

[Recursive mechanisms and controls](docs/recursive-learning.md) distinguish
the editable artifact, producer, phase, persistence and tested comparison.
The [complete catalog](docs/catalog.md#recursive-and-self-editing-systems)
also includes editable optimizers and research agents.

## Experiment records

| Study | Question | Released observations |
| --- | --- | --- |
| E1 · Preparation and use | How do source objectives and prediction reads affect deployment learning? | Three source seeds and paired recall/relation queries |
| E2 · Evidence validity | How does adaptation depend on identifying support and preserved visual evidence? | Three-seed AG News/VSR reliability crossing, relation tasks and 500 visual identities per dataset/backbone |
| E3 · State applicability | When should a learner retain, reset or route its state? | Five stream orders, collection/codebook crossings and memory-read controls |
| E4 · Feedback use | What does updating add to selection and experience reuse? | Static language/vision queries, 768 contextual predictions and 1,668 robot rollouts |
| E5A · Evidence-generator transfer | Do evolved supervision generators improve reset learners? | Two model families, three seeds, 24 lineages and 1,152 learner fits |

[Result tables](results/README.md) preserve negative and null outcomes alongside
positive effects. [Published measurements](results/source_reported.csv) retain
their source-local metrics and references.

## Reproduce results

```sh
python -m pip install -r requirements-replay.txt
python scripts/validate_repository.py
python scripts/replay_results.py
python scripts/replay_reliability.py
python scripts/replay_e5a.py
```

CPU replay verifies 20 E1–E4 paired contrasts, 768 frozen-context predictions,
240 support-reliability units and all 1,368 E5A result units. The [run guide](experiments/RUN.md)
covers model inference, adaptation and live robot execution. External source
commits and model identities are pinned in the
[implementation](experiments/official_sources.lock.json) and
[asset](experiments/model_assets.lock.json) records.

## Contribute and cite

Corrections, primary-source additions and reproducibility reports are welcome.
See [CONTRIBUTING.md](CONTRIBUTING.md) for record formats and checks.
[CITATION.cff](CITATION.cff) provides citation metadata for the collection.
Individual papers and external assets retain their authorship and
[original terms](THIRD_PARTY.md).
