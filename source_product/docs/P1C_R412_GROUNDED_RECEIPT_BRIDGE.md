# P1-C R4.12 grounded receipt bridge

The original R4.7 bridge remains supported. The new explicit compile_aas_grounded_mechanism_hints entry point accepts only R4.12 local SELECTED_LOCALLY results, original authorized document/goal and the producer's normalized scope metadata. It checks actual source offsets/text/hash, scope/channel mappings, selected subset equality to the full candidate pool, source/selection receipt links, goal spans, selected DAG digest, review flags and dependency scope. The full source DAG is referenced by digest rather than independently verified; these hashes are not signatures or semantic proof.

The current lag adapter is FIRST_ORDER_ARX1_INTEGER_DELAY/1, not the legacy placeholder; it remains an advisory, reviewed limited model. The new bridge compiles only the selected subset into feature/data requirements; no model-family pruning, training, retest, execution or new LLM calls. No R4.13 experimental model output is admitted. AAS's default path does not depend on autogen branch changes yet.

Dedicated CI checks out AAS at cac8c39af2b9844e95dda6dacfd9079d4eb7604a, generates actual R4.12 receipts from source code and tests positive, clarification, tampering and execution authorization rejection. This is software contract integration, not diagnostic performance or physical validation.
