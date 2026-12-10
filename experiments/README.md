# Controlled test-time learning experiments

The studies examine preparation, evidence, state reuse, feedback and recursive
update production across language, vision–language and action interfaces.

| Study | Design | Implementation | Results |
| --- | --- | --- | --- |
| E1 · Preparation and prediction use | Cross source objective and deployment update, with separate recall and relation queries | [Preparation](../code/ch8_study/e1.py) | [E1 records](../results/raw/main/E1_main_v1/) |
| E2 · Evidence validity | Vary support identifiability and adaptation/query visual evidence | [Language](../code/ch8_study/e2_language.py) · [Vision](../code/ch8_study/e2_vision.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E3 · State applicability | Cross collection and output-codebook changes, with reset, retention, routing and returning probes | [Streams](../code/ch8_study/e3.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E4 · Feedback and action | Compare selection, experience reuse and updating on fresh instances, shifts and live robot trials | [Feedback](../code/ch8_study/e4.py) · [Robot](../code/ch8_study/e4_robot.py) | [Result index](../results/README.md#e1e4-paired-effects) |
| E5A · Evidence-generator transfer | Exchange initial/evolved supervision on reset learners, crossing reference source and feedback | [Generator study](../code/registered_studies/supplement_v3/study.py) | [E5A records](../results/README.md#e5a-evidence-generator-transfer) |

## Protocols and assets

Learning goals follow each stage's evidence and evaluated task. The E2 support
reliability crossing diagnoses G3 adaptation within fixed AG News and VSR tasks.
E5A connects feedback-driven generator evolution (G4) to adaptation and
task-family transfer in reset learners (G3).

- [E1–E4 settings](protocols/e1_e4.json) specify cohorts, seeds, update budgets and endpoints.
- [Reliability and generator-transfer settings](protocols/evidence_reliability_and_generator_transfer.json) specify the three-seed AG News/TREC/VSR study.
- [Additional VSR cohort](protocols/e5a_vision_selected.json) specifies the seed-7201 observations.
- [Cohort records](cohorts/) identify disjoint development, adaptation and evaluation examples.
- [Official source commits](official_sources.lock.json) and [model identities](model_assets.lock.json) bind external implementations and weights.
- [Cohorts and parameter settings](amendments.md) describe the settings attached to released observations.
- [Evaluation units](diagnostics.md) define uncertainty and endpoint scope.

The robot feedback study evaluates eight candidates per generation in each of
the ES and frozen-centered search arms. Four antithetic perturbation pairs form
those eight candidates, each evaluated on two training starts. Four generations,
three seeds and two tasks produce 384 ES and 384 search adaptation rollouts.
Evaluating the three final policy arms on 50 held-out starts per task and seed
produces 900 further rollouts, for 1,668 in total.

## Reproduce

[Run the models](RUN.md) for inference and adaptation. To recompute published
paired effects from the released observations on CPU, run the commands below
from the repository root.

```sh
python -m pip install -r requirements-replay.txt
python scripts/validate_repository.py
python scripts/replay_results.py
python scripts/replay_reliability.py
python scripts/replay_e5a.py
```

[Results](../results/README.md) links quantitative summaries to their source
records. [Released cohorts](STATUS.md) lists the observations included here.

The [reliability implementation](../code/registered_studies/supplement_v3/study.py)
uses the same frozen code and cohort bindings as the E5A records. Each released
unit retains its probabilities, targets, update ledger and payload fingerprint.
