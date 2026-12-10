# Recursive learning

Recursive learning retains a change that affects later learning evidence or
the mechanism shaping later updates. The tested object determines the comparison.

| Claim | Tested object | Identifying comparison |
| --- | --- | --- |
| Task improvement | Updated solver | Frozen/reference computation with matched evidence and budget |
| Endogenous-evidence benefit | Evidence for the next update | Current and initial evidence sources under the same learning procedure |
| Solver transfer | Learned task state | Fresh queries, relations or deployment units under declared state access |
| Learning-mechanism transfer | Supervision generator, editor, evaluator or controller | Initial and evolved components applied to a common reset learner or shared targets |
| Sustained recursion | Later-learning benefit over generations | Repeated producer tests with matched compute and history access |

## Reading paths

- **Evidence recursion** includes TT-RSI's evolving references and TTSR's coupled Teacher/Student updates.
- **Source-trained update production** includes SEAL's self-edits and Agentic-TTT's adaptation, tool and skill selection.
- **Visual supervision** includes BaseRSI's internalization and EVA-RSI's evaluator learning.
- **Editable agents** include STOP, Hyperagents, DGM, Gödel Agent and AIDE².
- **Direct editor tests** include Waiting for Gödel's common-target comparison of initial and evolved editors.
- **Embodied diagnostics** includes PhysEvo's retained diagnostic tools and their role in later robot improvements.

[Mechanism records](../review/recursive_evidence.csv),
[strategy comparisons](../review/recursive_strategy_controls.csv) and
[editor comparisons](../review/recursive_editor_controls.csv) retain the
artifact, phase, feedback source, inspected passages and measured comparison.

## E5A evidence-generator transfer

E5A exchanges the support labels supplied by initial and evolved generators
under a fixed learner update. Qwen3-4B uses AG News and four-class TREC;
Qwen2.5-VL-3B uses a custom VSR relation-family partition. Seeds 8201–8203 cross
current/initial proposal sources and verified/corrupted feedback.

The upstream generator evolves from evaluated source outcomes (G4). Downstream
learners adapt specified classification or image–caption decisions (G3), with
new-family queries testing transfer. Target prompts declare the class meanings
or true/false rule. G2 task induction concerns supports that define the decision
relation to be applied to later queries.

[Released results](../results/README.md#e5a-evidence-generator-transfer) contain
24 complete lineages and 1,152 reset-learner fits, each trained for 32 steps and
evaluated at steps 0, 8 and 32. Generator exchange measures
the utility of evolved supervision. The current-minus-initial reference
contrast tests the contribution of changing proposals during evolution.
Cleared/shared-history comparisons evaluate source-evidence reuse. All three
comparisons use paired seed, episode and query identities.

The [additional seed-7201 VSR cohort](../results/e5a/cohort7201/) has its own
[protocol](../experiments/protocols/e5a_vision_selected.json) and endpoint records.
