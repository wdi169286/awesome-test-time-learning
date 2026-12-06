# Protocol amendments and exclusions

* E1 matched-task-loss interaction was added at review using an already frozen
  training grid, without retraining, checkpoint reselection or removing joint
  objectives. Both absolute outcomes and relative interactions remain visible.
* Pet eligibility checks use annotations alone before inference. Invalid image,
  trimap and empty-foreground cases are excluded in fixed order; development
  identities precede the next500 formal identities. Earlier partial runs are
  excluded. Cohort/selection manifests are retained with the visual raw jobs.
* E3 prompt runs originally inherited an already adapted context between arms.
  The invalid streams_02_main_v1 is excluded independently of effect sign.
  streams_02_main_v2 restores canonical context per arm; cache/prototype results
  are unchanged. Codebook changes do not redefine visual class semantics.
* E4 chat-template/disabled-thinking settings followed an inspected
  completion-form diagnostic. The cohort offset separates identities; old
  completion outcomes remain archived. The interface contrast is exploratory.
* E4 robot recovery uses isolated processes and reconciled cached episodes;
  episode and actor identity hashes prevent duplicate or mismatched trials.
* E5A initial16-step source gates failed. The visual32-step amendment retains
  all competence/learnability/grounding thresholds and passes on development.
  Language backbone qualification is source-only. The withdrawn handwritten
  diagnostic and quarantined language-v3 pool are not formal transfer evidence.

All E5A protocol versions retain their own budgets and immutable source hashes.
No protected outcome selects a task difficulty, recipe, seed or checkpoint.
