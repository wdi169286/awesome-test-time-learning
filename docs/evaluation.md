# Comparing deployment learners

Specify the learning problem before comparing an objective or state size.
A loss decrease establishes fit to that loss; its connection to a later answer,
class prediction or action requires a corresponding task evaluation.

| Dimension | Minimum record | Useful identifying comparison |
| --- | --- | --- |
| Information access | Context, support labels, views, feedback, teacher and verifier access | Updated and frozen predictors receive the same permitted evidence. |
| Source preparation | Initial checkpoint, learned writer/reader/controller, source data and compute | Include the prepared model before any deployment update. |
| Update and read | Objective, writable state, optimizer, read path, reset unit | Cross the update with its prediction use where the interface permits. |
| Subsequent use | Same question, fresh instances, new relation, changed distribution, live trial | Report these evaluation scopes separately. |
| State applicability | Admission, routing, decay, capacity, stream order, return behavior | Separate shared-semantic shifts from changed task bindings. |
| Feedback | Who generates it, source supervision, parsing and correctness check | Compare frozen selection and experience reuse with actual learning. |
| Cost | Extraction, adaptation, generation, retrieval, verification and interaction | State the amortization unit and include unsuccessful attempts. |
| Uncertainty | Source seeds, update seeds, stream orders, queries and episode starts | Preserve nesting and pairing; do not pool dependent observations as independent runs. |

## Interface-specific checks

**Language.** Observed-token fitting, support-defined induction and answer-policy
learning use different target visibility. Declare whether the original context
remains available after fitting. Match support order, output aggregation and
prompt access before attributing gains to an update.

**Contrastive vision–language.** Hold the candidate text set and frozen view
selection fixed. Change adaptation evidence and query evidence independently.
Confidence across destructive crops can repeat the same perceptual mistake.

**Generative vision–language.** Record accessible image facts, answer parsing,
judge preparation and which answer tokens receive credit. Visual sensitivity
and cross-view agreement do not independently establish answer correctness.

**Actions.** A changed policy induces a changed observation distribution.
Evaluate each branch under its own live execution and independent completion
checks. Historical recall, action prediction, perceived progress and strict
completion answer different questions.

## Reading measurements

Published scores in `results/source_reported.csv` preserve their original
benchmark, metric, reference, page/table locator and scope warning. They are
not pooled with newly run observations. Preparation-plus-update comparisons
must not be relabeled as isolated deployment increments. Relative latency,
task progress and binary success retain their original metrics.

Controlled observations are in `results/raw/main/`. Their job identifiers bind
configuration, code, model and independent units. Historical exploratory records
under `results/raw/archived/` keep their original recording units and are outside
the completed main-job inventory. Protocol amendments record changes and the
excluded predecessors rather than silently replacing them.

The bounded robot actor changes 14 residual-action parameters around one
released recurrent-TTT policy. Its 1,668 formal rollouts comprise 768 adaptation
and 900 evaluation episodes across two tasks. This tests feedback-optimized
actions; it does not reproduce full-backbone TT-VLA training.
