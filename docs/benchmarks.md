# Benchmarks and evaluation access

Benchmark size and adaptation access are different quantities. Report the
identities actually used, the update/reset unit and which information is visible
at prediction time. The catalog links the original benchmark references.

| Interface | Resources | What to record |
| --- | --- | --- |
| Language context | RULER, LongBench v2 | Context length, task set, answer visibility, original-context access and query count |
| Support-defined relations | ARC-AGI-1, BIG-Bench Hard | Support construction, source task preparation, transformations, aggregation and attempt limit |
| Language feedback | AIME, MATH-500 | Problem reuse versus disjoint transfer, answer parser, sampling budget, reward and verifier access |
| Contrastive visual prediction | ImageNet, ImageNet-A/R, Oxford-IIIT Pet, CIFAR-10/10.1 | Candidate class set, view selection, stream correlation, semantic preservation and reset boundary |
| Visual concepts | Bongard-HOI | Positive/negative support, concept split and separate query |
| Generated visual answers | MMMU, Visual Spatial Reasoning | Image access, caption/question split, generated-answer parsing and independent grounding checks |
| Memory-dependent actions | RoboMME, RMBench | Historical cue availability, observation/action memory, episode starts and strict completion |
| Adaptation and control | LIBERO, SimplerEnv | Task suite/subset, embodiment, source demonstrations, environment changes and branch-specific rollouts |

The released visual intervention uses 500 eligible Oxford-IIIT Pet test
identities after a disjoint development cohort, with trimaps used to construct
interventions rather than as model inputs. VSR in the E5A protocol uses a custom
predicate-family split inside a pinned random split; it is not the official
zero-shot benchmark. The two-task robot study is a subset of RoboMME and must
not be presented as an all-task benchmark result.

[Browse benchmark references](catalog.md#benchmarks) or consult the frozen
[protocols](../experiments/protocols/) and [cohort bindings](../experiments/cohorts/).
Dataset images and model weights are acquired from their official publishers.
