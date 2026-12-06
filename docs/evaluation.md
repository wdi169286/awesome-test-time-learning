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
| Uncertainty | Source seeds, update seeds, stream orders, queries and episode starts | Preserve the hierarchy of independent runs and their paired observations. |

## Interface-specific checks

**Language.** Observed-token fitting, support-defined induction and answer-policy
learning use different target visibility. Declare whether the original context
remains available after fitting. Match support order, output aggregation and
prompt access before attributing gains to an update.

**Contrastive vision–language.** Hold the candidate text set and frozen view
selection fixed. Change adaptation evidence and query evidence independently.
Confidence across destructive crops can repeat the same perceptual mistake.

**Generative vision–language.** Record accessible image facts, answer parsing,
judge preparation and which answer tokens receive credit. Independent answer checks measure correctness alongside visual sensitivity
and cross-view agreement.

**Actions.** A changed policy induces a changed observation distribution.
Evaluate each branch under its own live execution and independent completion
checks. Historical recall, action prediction, perceived progress and strict
completion answer different questions.

## Reading measurements

Published scores in `results/source_reported.csv` preserve their original
benchmark, metric, reference, page/table locator and scope warning. Source preparation and deployment fitting have separate comparison fields.
Relative latency, task progress and binary success retain their original metrics.

Controlled observations are in [the result index](../results/README.md).
Job identifiers bind configuration, code, model and independent units.
The robot study changes 14 residual-action parameters around one released
recurrent-TTT policy and measures live completion in 1,668 formal rollouts.
