# Cohorts and parameter settings

| Study | Settings attached to the released observations |
| --- | --- |
| E1 | Matched source episodes and optimizer steps, with source-objective, deployment-update and prediction-use crossings. Absolute accuracy and paired interactions share the same training grid. |
| E2 Pet | Annotation-only eligibility checks precede inference. Invalid images, invalid trimaps and empty foregrounds are removed in fixed order. The first 100 eligible identities form the development cohort and the next 500 form the evaluation cohort. |
| E3 prompt streams | Each comparison arm starts from canonical prompt parameters. Collection identity and output codebook vary independently while visual class semantics remain fixed. |
| E4 language | Chat-template and thinking settings are protocol-bound. The cohort offset separates experimental identities. |
| E4 robot | Isolated episode workers, unique actor hashes and cached episode identities reconcile 768 adaptation and 900 evaluation rollouts. |
| E5A visual | The student uses 32 update steps. Source gates require 60–90% frozen accuracy, an oracle-support gain of at least three percentage points and an image-present advantage of at least five points. |

Configuration and cohort hashes accompany the raw observations. Development
examples select settings before protected evaluation. Original admission
measurements are in [the admission records](../results/admission/).
