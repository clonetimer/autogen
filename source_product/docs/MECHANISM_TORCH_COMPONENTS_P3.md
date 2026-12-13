# R1.0 P3 — PyTorch component factories

## Scope

Provide a fixed allowlist of executable PyTorch modules behind the P1 component IDs. These are reusable neural building blocks, not a complete automatically generated diagnosis model. The factory does not dynamically import arbitrary classes or execute expressions from a knowledge graph.

## Initial implementations

- Slow-dynamics SSM: diagonal recurrent state update with learned decay.
- Transient TCN: length-preserving short-window temporal convolution.
- Multi-scale temporal encoder: parallel odd-kernel convolution branches and fusion.
- Equipment-topology GNN: normalized adjacency message passing over declared nodes.
- Differentiable physics: allowlisted two-input arithmetic operations.
- Conditional state transition: GRU cell conditioned on state and command sequences.
- Shared group encoder: shared encoder over caller-declared non-overlapping channel groups.
- Physics-residual learner: observation plus aligned observation-minus-prediction residual.

## Execution contracts

Temporal modules use [batch,time,channels]. The topology GNN uses [batch,nodes,features] plus a declared [nodes,nodes] adjacency matrix. The conditional transition receives aligned state and command sequences. The residual learner requires identical observation/prediction shapes. The physics module accepts only an allowlisted operation and does not establish equation validity; upstream reviewed mechanism and unit contracts remain mandatory.

## Validation

Tests exercise all eight forward paths, shape refusal, adjacency checks, explicit operation allowlisting, gradients for differentiable physics, and strict state_dict save/reload prediction parity for every trainable component.

## Limitations

No full topology-to-model compiler, optimizer/training orchestration, fold-local preprocessing, resource sandbox, deployed artifact manifest, or independent diagnostic-performance claim is included. Those remain subsequent integration and experiment tasks.
