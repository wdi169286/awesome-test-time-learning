# Controlled test-time learning experiments

The studies examine preparation, evidence, state reuse, feedback and recursive
update production across language, vision–language and action interfaces.

| Study | Design | Implementation | Results |
| --- | --- | --- | --- |
| E1 · Preparation and prediction use | Cross source objective and deployment update, with separate recall and relation queries | [Preparation](../code/ch8_study/e1.py) | [E1 records](../results/raw/main/E1_main_v1/) |
| E2 · Evidence validity | Vary support identifiability and adaptation/query visual evidence | [Language](../code/ch8_study/e2_language.py) · [Vision](../code/ch8_study/e2_vision.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E3 · State applicability | Cross collection and output-codebook changes, with reset, retention, routing and returning probes | [Streams](../code/ch8_study/e3.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E4 · Feedback and action | Compare selection, experience reuse and updating on fresh instances, shifts and live robot trials | [Feedback](../code/ch8_study/e4.py) · [Robot](../code/ch8_study/e4_robot.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E5A · Producer transfer | Apply initial and evolved producers to common reset learners under source-only admission gates | [Producer test](../code/ch8_study/followup_v2/study.py) | [E5A records](../results/README.md#e5a-producer-transfer) |

## Protocols and assets

- [E1–E4 settings](protocols/e1_e4.json) specify cohorts, seeds, update budgets and endpoints.
- [E5A visual settings](protocols/e5a_vision_selected.json) specify evolution and student-transfer budgets.
- [Cohort records](cohorts/) identify disjoint development, adaptation and evaluation examples.
- [Official source commits](official_sources.lock.json) and [model identities](model_assets.lock.json) bind external implementations and weights.
- [Cohorts and parameter settings](amendments.md) describe the settings attached to released observations.
- [Evaluation units](diagnostics.md) define uncertainty and endpoint scope.

## Reproduce

[Run the models](RUN.md) for inference and adaptation. To recompute published
paired effects from the released observations on CPU, run the commands below
from the repository root.

```sh
python -m pip install -r requirements-replay.txt
python scripts/validate_repository.py
python scripts/replay_results.py
```

[Results](../results/README.md) links quantitative summaries to their source
records. [Released cohorts](STATUS.md) lists the observations included here.
