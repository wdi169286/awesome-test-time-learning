# Literature search and selection

The review covers learning during deployment in language models, contrastive
and generative vision–language models, and vision–language–action models.
The main search closed on 29 November 2026. Targeted additions and source
verification extend through 6 December 2026.

## Search strategy

Sources comprise arXiv, OpenReview, conference proceedings and publisher sites.
Searches combine deployment-learning terms with model-family and mechanism
terms. Reference tracing connects related reviews, original methods, official
implementations and later evaluations.

| Search family | Deployment terms | Complementary terms |
| --- | --- | --- |
| Language models | test-time learning, test-time training, test-time adaptation | language model, LLM, context compression, fast weights, learned memory |
| Support-defined learning | test-time training, adaptation | few-shot learning, in-context learning, task induction, meta-learning |
| Contrastive vision–language | test-time adaptation, test-time prompt tuning | CLIP, vision-language, prototype, cache, entropy |
| Generative vision–language | test-time learning, test-time reinforcement learning | multimodal, visual reasoning, answer feedback, self-distillation |
| Vision–language–action | test-time training, online adaptation | VLA, robotics, action, memory, state grounding, visual progress |
| Recursive learning | recursive self-improvement, self-editing, self-evolving | test-time, agent, teacher, evaluator, update producer |

Within a search family, alternative terms expand the vocabulary. Model or
mechanism terms narrow a deployment-learning search. Titles and abstracts
identify candidates for inspection of the method, evaluation and relevant
implementation.

## Selection and versions

A core study specifies all four elements below.

1. Experience available during deployment.
2. A fitted or revised predictor, estimator or reusable state.
3. A read path from that change to an answer, class prediction or action.
4. A corresponding task evaluation.

Classical vision methods provide mechanism references. Frozen retrieval,
selection and voting provide comparison procedures. Dataset papers document
evaluation resources, and related reviews support literature discovery.
These roles are recorded separately from model-family methods in the catalog.

Preprint and proceedings versions share a paper identifier. Source inspection
records retain the version, inspected range and available document hash.
Support supervision, persistence and prediction access distinguish variants
within a paper. Each variant has its own evidence record.

Learning goals are assigned to each learned component using its training
evidence and evaluated task. A component can receive multiple goals when its
task tests address several learning needs. Multistage methods retain a separate
assignment for each stage. Source-feedback evolution of a generator
and adaptation of the recipient learner receive separate stage assignments.

## Records

| Record | Contents |
| --- | --- |
| [Literature index](../data/papers.csv) | 108 references with titles, primary links, official code links and navigation groups |
| [Source inspection](sources.csv) | Inspected source versions, coverage and available PDF hashes |
| [Learning goals](task_goals.csv) | Variant-level evidence, writable state, prediction use and task tests |
| [Recursive mechanisms](recursive_evidence.csv) | Retained artifacts, producer roles and source or deployment phases |
| [Strategy comparisons](recursive_strategy_controls.csv) | Published interventions on evidence and update production |
| [Editor comparisons](recursive_editor_controls.csv) | Initial and evolved editors, target learners and matched controls |
| [Published measurements](../results/source_reported.csv) | 50 source-local score extractions with metrics, comparators and locators |
| [Controlled experiments](../experiments/README.md) | E1–E5A protocols, implementations and released observations |

Inspection depth distinguishes complete scientific main texts, selected
sections, benchmark metadata and background records. Paper identifiers join
the catalog and source ledger. Variant and measurement records retain the
units needed for their respective comparisons.

## Quantitative selection

Thirteen directly consulted papers supply 50 result pairs spanning G1–G4 and
language, vision–language and action models. Selection uses identifiable
within-paper adapted/reference comparisons. The [30 displayed comparisons](source_result_selection.csv)
retain the direct source separately from the method's original paper. TPT
entries are extracted from TDA's common comparison, using the handcrafted
CLIP prompt-ensemble reference. TLM's 0–1 exact-match scores use a recorded
factor of 100 for percentage display.
