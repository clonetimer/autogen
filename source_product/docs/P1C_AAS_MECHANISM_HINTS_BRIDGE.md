# P1-C AAS mechanism-hints bridge

This branch adds a deterministic bridge from AAS R4.7 document-grounded hypotheses to the existing AutoGen R95/R96 design workflow.

## Contract boundary

AAS remains the owner of document retrieval, LLM hypothesis expansion, evidence references and operator review. AutoGen validates the AAS receipt and compiles physical feature/data requirements. It does not call another LLM, train from hypothesis labels, change the predeclared algorithm family list or access validation/calibration/final data.

The bridge validates:
- AAS schema/status and safety flags;
- document, scope, input and receipt SHA-256 digests;
- every source span's character offsets and text hash;
- candidate channel IDs, family-specific assumptions/signals and simulator contract;
- candidate evidence/contradiction spans against the source evidence list;
- optional R96 pipeline study digest and TRAIN-only scope.

## Planning output

For each candidate, the bridge emits the required channels, timebase, sampling, sweep or context metadata, the solver owner/status and an operator action. It explicitly records that generic mechanism feature execution is not yet implemented in AutoGen.

The mechanism family is not mapped to a classifier family. A lagged physical response does not imply that a particular estimator is correct. Existing torch_like model candidates remain the predeclared set from the TaskSpec.

DOR remains an advisory active-evidence planner. The bridge will not create parameter particles, invent a forward solver or mark ISGN ready. DOR execution stays blocked until a reviewed forward solver and declared simulation bank exist.

## Token and execution budget

This bridge is deterministic: zero additional LLM calls and zero additional LLM tokens. It does not execute training, scoring, experiments or actuator commands. Its output is an operator-review manifest only.

## Acceptance

Offline tests cover valid receipt compilation, exact evidence binding, receipt tampering, counter-hypothesis retention, pipeline-study integrity and unchanged candidate algorithm families. No scientific accuracy, device-level validity or production qualification is inferred.
