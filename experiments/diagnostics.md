# Evaluation units

| Study | Unit and endpoint |
| --- | --- |
| E1 | Three source seeds and paired task episodes in a compact learner. Recall and relation queries have separate endpoints. |
| E2 language | Three update seeds and matched support/query tasks in the declared affine-parity family. Support identifiability is computed within that family. |
| E2 visual | Three augmentation seeds and 500 identities per dataset/backbone. Erased adaptation with an intact query measures update-side effects. Intact adaptation with an erased query measures use of additional instance evidence. |
| E3 | Five stream orders, paired probe identities and a fixed class set. Memory-read controls use paired starts under one released robot checkpoint. |
| E4 static | Three update seeds, fresh and shifted queries, and reference-specific paired accuracy. Answer positions remain nested within a query. |
| E4 robot | Three search/update seeds, two fixed tasks and 50 held-out starts per task. The actor has 14 residual-action parameters around a released recurrent-TTT policy. |
| E5A | Each lineage has a producer seed and feedback condition. Student fits share reset-learner and query cohorts across producer checkpoints. |

Archived compact-model observations retain their original five-source-seed
design. The [completed-job inventory](../provenance/completed_jobs.json)
identifies the E1–E4 cohorts used in the result replay.
