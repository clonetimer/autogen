import pytest

torch = pytest.importorskip("torch")

from phm_design.mechanism_torch_components import (
    ComponentBuildError, build_component,
)


def test_allowlisted_component_factories_produce_expected_shapes():
    x = torch.randn(2, 24, 4)
    assert build_component("slow_dynamics_ssm", input_channels=4, hidden_size=8)(x).shape == (2, 24, 8)
    assert build_component("transient_tcn", input_channels=4, hidden_size=8)(x).shape == (2, 24, 8)
    assert build_component("multiscale_temporal", input_channels=4, hidden_size=8)(x).shape == (2, 24, 8)
    assert build_component("shared_group_encoder", input_channels=4, hidden_size=8, groups=((0, 1), (2, 3)))(x).shape == (2, 24, 2, 8)
    assert build_component("physics_residual_learner", channels=4, hidden_size=8)(x, x * 0.9).shape == (2, 24, 8)


def test_topology_gnn_uses_declared_adjacency():
    module = build_component("equipment_topology_gnn", node_features=3, hidden_size=5)
    x = torch.randn(2, 4, 3)
    adjacency = torch.tensor([
        [0., 1., 0., 0.],
        [1., 0., 1., 0.],
        [0., 1., 0., 1.],
        [0., 0., 1., 0.],
    ])
    assert module(x, adjacency).shape == (2, 4, 5)
    with pytest.raises(ValueError, match="adjacency"):
        module(x, torch.eye(3))


def test_physics_operations_are_differentiable_and_allowlisted():
    module = build_component("differentiable_physics", operation="temperature_span")
    x = torch.tensor([[300.0, 290.0]], requires_grad=True)
    y = module(x)
    assert torch.equal(y, torch.tensor([10.0]))
    y.sum().backward()
    assert torch.equal(x.grad, torch.tensor([[1.0, -1.0]]))
    with pytest.raises(ComponentBuildError, match="unsupported physics operation"):
        build_component("differentiable_physics", operation="arbitrary_python")


def test_conditional_transition_requires_aligned_state_and_command():
    module = build_component("conditional_state_transition", state_size=3, command_size=2, hidden_size=6)
    state, command = torch.randn(2, 12, 3), torch.randn(2, 12, 2)
    assert module(state, command).shape == (2, 12, 6)
    with pytest.raises(ValueError, match="must match"):
        module(state, command[:, :-1])


def test_component_factory_rejects_unknown_or_invalid_configuration():
    with pytest.raises(ComponentBuildError, match="unknown component"):
        build_component("unregistered", hidden_size=8)
    with pytest.raises(ComponentBuildError, match="positive integer"):
        build_component("transient_tcn", input_channels=0, hidden_size=8)
    with pytest.raises(ComponentBuildError, match="must not overlap"):
        build_component("shared_group_encoder", input_channels=4, hidden_size=8, groups=((0, 1), (1, 2)))


def test_state_dict_save_reload_prediction_parity():
    torch.manual_seed(7)
    x = torch.randn(2, 16, 4)
    source = build_component("multiscale_temporal", input_channels=4, hidden_size=8)
    source.eval()
    expected = source(x)
    state = {key: value.detach().clone() for key, value in source.state_dict().items()}
    restored = build_component("multiscale_temporal", input_channels=4, hidden_size=8)
    restored.load_state_dict(state, strict=True)
    restored.eval()
    actual = restored(x)
    assert torch.equal(expected, actual)


def test_all_trainable_components_preserve_state_dict_prediction_parity():
    torch.manual_seed(19)
    adjacency = torch.tensor([[0., 1.], [1., 0.]])
    cases = [
        ("slow_dynamics_ssm", {"input_channels": 2, "hidden_size": 4}, (torch.randn(2, 8, 2),)),
        ("transient_tcn", {"input_channels": 2, "hidden_size": 4}, (torch.randn(2, 8, 2),)),
        ("multiscale_temporal", {"input_channels": 2, "hidden_size": 4}, (torch.randn(2, 8, 2),)),
        ("equipment_topology_gnn", {"node_features": 3, "hidden_size": 4},
         (torch.randn(2, 2, 3), adjacency)),
        ("conditional_state_transition", {"state_size": 2, "command_size": 1, "hidden_size": 4},
         (torch.randn(2, 8, 2), torch.randn(2, 8, 1))),
        ("shared_group_encoder", {"input_channels": 2, "hidden_size": 4, "groups": ((0,), (1,))},
         (torch.randn(2, 8, 2),)),
        ("physics_residual_learner", {"channels": 2, "hidden_size": 4},
         (torch.randn(2, 8, 2), torch.randn(2, 8, 2))),
    ]
    for component_id, configuration, inputs in cases:
        original = build_component(component_id, **configuration).eval()
        expected = original(*inputs)
        restored = build_component(component_id, **configuration).eval()
        restored.load_state_dict(original.state_dict(), strict=True)
        actual = restored(*inputs)
        assert torch.equal(expected, actual), component_id
