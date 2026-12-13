"""Allowlisted PyTorch factories for mechanism-matched neural components.

These modules implement tensor transforms only. Component selection, graph
evidence binding, typed-edge checks, training budgets and model qualification
remain separate controls.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ComponentBuildError(ValueError):
    """Raised for unknown component IDs or invalid factory configuration."""


def _positive(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ComponentBuildError(f"{name} must be a positive integer")
    return value


class SlowDynamicsSSM(nn.Module):
    """Small diagonal recurrent state-space encoder; input [B,T,C]."""

    def __init__(self, input_channels: int, hidden_size: int):
        super().__init__()
        self.input_channels = _positive("input_channels", input_channels)
        self.hidden_size = _positive("hidden_size", hidden_size)
        self.input_projection = nn.Linear(input_channels, hidden_size)
        self.decay_logits = nn.Parameter(torch.zeros(hidden_size))
        self.output_projection = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_channels:
            raise ValueError("expected [batch,time,input_channels]")
        u = torch.tanh(self.input_projection(x))
        decay = torch.sigmoid(self.decay_logits).view(1, -1)
        state = torch.zeros_like(u[:, 0, :])
        outputs = []
        for step in range(u.shape[1]):
            state = decay * state + (1.0 - decay) * u[:, step, :]
            outputs.append(self.output_projection(state))
        return torch.stack(outputs, dim=1)


class TransientTCN(nn.Module):
    """Short-receptive-field temporal convolution; input [B,T,C]."""

    def __init__(self, input_channels: int, hidden_size: int, kernel_size: int = 3):
        super().__init__()
        self.input_channels = _positive("input_channels", input_channels)
        self.hidden_size = _positive("hidden_size", hidden_size)
        self.kernel_size = _positive("kernel_size", kernel_size)
        if kernel_size % 2 == 0:
            raise ComponentBuildError("kernel_size must be odd for length preservation")
        self.conv = nn.Conv1d(input_channels, hidden_size, kernel_size, padding=kernel_size // 2)
        self.norm = nn.BatchNorm1d(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_channels:
            raise ValueError("expected [batch,time,input_channels]")
        y = self.norm(self.conv(x.transpose(1, 2)))
        return torch.relu(y).transpose(1, 2)


class MultiScaleTemporal(nn.Module):
    """Parallel temporal branches with explicit kernel scales; input [B,T,C]."""

    def __init__(self, input_channels: int, hidden_size: int, kernels: Sequence[int] = (3, 7, 15)):
        super().__init__()
        self.input_channels = _positive("input_channels", input_channels)
        self.hidden_size = _positive("hidden_size", hidden_size)
        kernel_values = tuple(kernels)
        if not kernel_values or any(
            isinstance(k, bool) or not isinstance(k, int) or k < 1 or k % 2 == 0
            for k in kernel_values
        ):
            raise ComponentBuildError("kernels must be a non-empty sequence of positive odd integers")
        self.kernels = kernel_values
        self.branches = nn.ModuleList([
            nn.Conv1d(input_channels, hidden_size, k, padding=k // 2)
            for k in kernel_values
        ])
        self.fusion = nn.Conv1d(hidden_size * len(kernel_values), hidden_size, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_channels:
            raise ValueError("expected [batch,time,input_channels]")
        channels_first = x.transpose(1, 2)
        merged = torch.cat([torch.relu(branch(channels_first)) for branch in self.branches], dim=1)
        return self.fusion(merged).transpose(1, 2)


class EquipmentTopologyGNN(nn.Module):
    """One-step normalized message passing; input [B,N,F], adjacency [N,N]."""

    def __init__(self, node_features: int, hidden_size: int):
        super().__init__()
        self.node_features = _positive("node_features", node_features)
        self.hidden_size = _positive("hidden_size", hidden_size)
        self.self_projection = nn.Linear(node_features, hidden_size)
        self.neighbor_projection = nn.Linear(node_features, hidden_size)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.node_features:
            raise ValueError("expected node features [batch,nodes,features]")
        if adjacency.ndim != 2 or adjacency.shape != (x.shape[1], x.shape[1]):
            raise ValueError("adjacency must be [nodes,nodes] and match input nodes")
        adjacency = adjacency.to(device=x.device, dtype=x.dtype)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = adjacency / degree
        neighbors = torch.einsum("nm,bmf->bnf", normalized, x)
        return torch.relu(self.self_projection(x) + self.neighbor_projection(neighbors))


class DifferentiablePhysics(nn.Module):
    """Allowlisted differentiable arithmetic; units and applicability checked upstream."""

    _OPERATIONS = {"difference", "sum", "temperature_span"}

    def __init__(self, operation: str):
        super().__init__()
        if operation not in self._OPERATIONS:
            raise ComponentBuildError(f"unsupported physics operation: {operation}")
        self.operation = operation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != 2:
            raise ValueError("physics operation expects exactly two final-dimension inputs")
        left, right = x[..., 0], x[..., 1]
        if self.operation == "sum":
            return left + right
        return left - right


class ConditionalStateTransition(nn.Module):
    """Command-conditioned GRU transition; state [B,T,S], command [B,T,U]."""

    def __init__(self, state_size: int, command_size: int, hidden_size: int):
        super().__init__()
        self.state_size = _positive("state_size", state_size)
        self.command_size = _positive("command_size", command_size)
        self.hidden_size = _positive("hidden_size", hidden_size)
        self.cell = nn.GRUCell(state_size + command_size, hidden_size)

    def forward(self, state: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        if state.ndim != 3 or state.shape[-1] != self.state_size:
            raise ValueError("state must be [batch,time,state_size]")
        if command.ndim != 3 or command.shape[-1] != self.command_size:
            raise ValueError("command must be [batch,time,command_size]")
        if state.shape[:2] != command.shape[:2]:
            raise ValueError("state and command batch/time dimensions must match")
        hidden = state.new_zeros((state.shape[0], self.hidden_size))
        outputs = []
        for step in range(state.shape[1]):
            joined = torch.cat((state[:, step, :], command[:, step, :]), dim=-1)
            hidden = self.cell(joined, hidden)
            outputs.append(hidden)
        return torch.stack(outputs, dim=1)


class SharedGroupEncoder(nn.Module):
    """Shared encoder over declared non-overlapping channel groups; input [B,T,C]."""

    def __init__(self, input_channels: int, hidden_size: int, groups: Sequence[Sequence[int]]):
        super().__init__()
        self.input_channels = _positive("input_channels", input_channels)
        self.hidden_size = _positive("hidden_size", hidden_size)
        normalized = tuple(tuple(group) for group in groups)
        if not normalized or any(not group for group in normalized):
            raise ComponentBuildError("groups must be non-empty")
        flattened = [index for group in normalized for index in group]
        if any(isinstance(i, bool) or not isinstance(i, int) for i in flattened):
            raise ComponentBuildError("group indices must be integers")
        if any(i < 0 or i >= input_channels for i in flattened):
            raise ComponentBuildError("group index out of range")
        if len(flattened) != len(set(flattened)):
            raise ComponentBuildError("groups must not overlap")
        self.groups = normalized
        self.encoder = nn.Sequential(nn.Linear(1, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.input_channels:
            raise ValueError("expected [batch,time,input_channels]")
        pooled = [x[..., list(group)].mean(dim=-1, keepdim=True) for group in self.groups]
        return torch.stack([self.encoder(value) for value in pooled], dim=2)


class PhysicsResidualLearner(nn.Module):
    """Learns from aligned prediction/observation residual pairs; input [B,T,C]."""

    def __init__(self, channels: int, hidden_size: int):
        super().__init__()
        self.channels = _positive("channels", channels)
        self.hidden_size = _positive("hidden_size", hidden_size)
        self.encoder = nn.Sequential(
            nn.Linear(channels * 2, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, observation: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        if observation.shape != prediction.shape or observation.ndim != 3:
            raise ValueError("observation and prediction must share [batch,time,channels] shape")
        if observation.shape[-1] != self.channels:
            raise ValueError("channel count mismatch")
        residual = observation - prediction
        return self.encoder(torch.cat((observation, residual), dim=-1))


_FACTORIES = {
    "slow_dynamics_ssm": SlowDynamicsSSM,
    "transient_tcn": TransientTCN,
    "multiscale_temporal": MultiScaleTemporal,
    "equipment_topology_gnn": EquipmentTopologyGNN,
    "differentiable_physics": DifferentiablePhysics,
    "conditional_state_transition": ConditionalStateTransition,
    "shared_group_encoder": SharedGroupEncoder,
    "physics_residual_learner": PhysicsResidualLearner,
}


def build_component(component_id: str, **configuration: object) -> nn.Module:
    """Instantiate only registered component classes; no dynamic imports."""
    factory = _FACTORIES.get(component_id)
    if factory is None:
        raise ComponentBuildError(f"unknown component: {component_id}")
    try:
        return factory(**configuration)
    except TypeError as exc:
        raise ComponentBuildError(f"invalid configuration for {component_id}: {exc}") from exc
