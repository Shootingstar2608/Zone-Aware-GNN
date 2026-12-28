import torch

from models.baselines import LSTMBaseline
from models.zone_aware_gnn import ZoneAwareAHGNN


def test_lstm_receives_time_major_node_feature_sequence():
    model = LSTMBaseline(num_nodes=2, in_channels=2, out_channels=1, hidden_dim=4, num_layers=1)
    # X[b, node, time, feature] encodes each axis distinctly.
    X = torch.zeros(1, 2, 3, 2)
    for node in range(2):
        for step in range(3):
            for feat in range(2):
                X[0, node, step, feat] = 100 * node + 10 * step + feat

    captured = {}
    handle = model.lstm.register_forward_pre_hook(
        lambda _module, args: captured.setdefault("sequence", args[0].detach().clone())
    )
    out = model(X)
    handle.remove()

    expected = X.permute(0, 2, 1, 3).reshape(1, 3, 4)
    assert torch.equal(captured["sequence"], expected)
    assert out.shape == (1, 2, 1)
    out.sum().backward()
    assert model.lstm.weight_ih_l0.grad is not None
    assert torch.isfinite(model.lstm.weight_ih_l0.grad).all()


def _make_zone_model(use_zone_concat=True):
    torch.manual_seed(17)
    model = ZoneAwareAHGNN(
        num_nodes=3, num_zones=2, in_channels=4, hidden_channels=8,
        out_channels=2, node_embed_dim=4, zone_embed_dim=3,
        num_time_labels=4, num_layers=2, use_zone_concat=use_zone_concat,
    )
    model.use_zone_adj = False
    model.use_zone_weight = False
    model.eval()
    return model


def test_zone_concat_changes_output_and_receives_gradient():
    model = _make_zone_model(use_zone_concat=True)
    X = torch.randn(2, 3, 4)
    Z1 = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    Z2 = torch.tensor([[0., 1.], [1., 0.], [0., 1.]])
    time_idx = torch.tensor([0, 1])

    y1 = model(X, Z1, time_idx)
    y2 = model(X, Z2, time_idx)
    assert not torch.allclose(y1, y2), "zone_concat output must depend on Z"

    model.zero_grad(set_to_none=True)
    model(X, Z1, time_idx).sum().backward()
    grads = [p.grad for p in model.zone_emb.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_zone_blind_variant_does_not_depend_on_zone_labels():
    model = _make_zone_model(use_zone_concat=False)
    X = torch.randn(2, 3, 4)
    Z1 = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    Z2 = 1.0 - Z1
    time_idx = torch.tensor([0, 1])
    assert torch.allclose(model(X, Z1, time_idx), model(X, Z2, time_idx))
