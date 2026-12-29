# R1.0 P1c — V10 mechanism graph binding

## Scope

This adapter consumes the V10 phm.autogen.mechanism.v1 knowledge-card shape and binds a component match to exact graph, channel, relation, evidence, dataset-role and split identities. It is a deterministic audit boundary, not a source-document authenticator, causal discovery engine, trainer or qualification authority.

## Binding rules

- Graph entity, channel, evidence and relation IDs must be unique within their respective namespaces.
- Only channels explicitly marked use=input and with a known role can enter the candidate input set. Excluded/review-only/unknown channels are refused.
- Every selected relation must resolve all endpoint IDs and evidence IDs. Channel endpoints must belong to the selected channel set.
- A relation contributes its relation kind to matching only when V10 validates the complete card and compiles that edge as documented REFERENCE. Include condition channels in the selection. Mixed hypotheses and retrospective observations cannot qualify the edge. A document attached to an unrelated edge cannot upgrade a hypothesis-only control/transfer edge.
- PROPOSED hypotheses and RETROSPECTIVE evidence are retained in the source graph but cannot satisfy the reviewed evidence gate in this first adapter.
- Design is TRAIN-only. The caller must provide a SHA-256 split digest from its governed dataset manifest. VALIDATION/FINAL roles are rejected.
- The receipt records the canonical graph digest, exact selected IDs, accepted evidence IDs, task, sample count, resource limits and match decision.

## Receipt limitations

The graph digest proves which graph payload was supplied to the matcher; it does not authenticate the documents named by evidence records. external_source_authentication=false is explicit. A graph REFERENCE scope is a reviewed declaration within the knowledge card, not an independent signature or proof that the physical relation is true.

The adapter currently accepts the knowledge-card schema phm.autogen.mechanism.v1. The generated phm.autogen.information-graph.v1 view is not accepted as a substitute because its projection has different semantics and must not silently replace the source card.

## Validation

Focused tests cover valid binding, edge-local evidence, proposed hypothesis refusal, unknown/excluded channels, unresolved endpoints/evidence, split-role refusal, schema mismatch and duplicate IDs. The separate [TRAIN selection entry point](MECHANISM_SELECTION_CN.md) recomputes the V10 graph and observations from the card and a segmented training prefix.
