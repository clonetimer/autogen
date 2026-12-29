# R1.0 P2 — Typed tensor and temporal edge contracts

## Purpose

Add a design-time type checker between neural component ports. A connection is not considered valid merely because two components appear in the same topology DAG. The checker compares semantic identity, dtype, shape, physical unit, sample clock, time axis and tensor layout.

## Rules

- Semantic mismatch, incompatible fixed dimensions, unknown unit conversion, unknown sample clock, rank mismatch and undeclared time-axis mapping are hard refusals.
- Numeric dtype changes require an explicit dtype-cast adapter.
- Known unit conversions require an explicit affine adapter. The initial registry covers K/degC, Pa/kPa and bar/Pa.
- Sample-rate differences require an explicit resampling adapter. Downsampling declares anti-aliasing as mandatory.
- Dynamic dimensions require explicit shape assertions; layout and time-axis changes require explicit reorder/transpose adapters.
- The checker never inserts adapters, performs tensor operations or trains a model. The caller must supply an adapter chain that exactly matches the reported requirements.

## Limits

This is a static contract layer, not a runtime PyTorch execution engine. It does not infer unit equivalence from names, guess sampling clocks, or certify signal synchronization. Adapter implementations and train/save/reload parity remain P3 work.
