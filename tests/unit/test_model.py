"""Tests for the neural network architecture — shapes, forward pass, gradient flow."""

import torch

from alphacraft.model.encoder import EntityEncoder, SpatialEncoder
from alphacraft.model.core import TemporalCore
from alphacraft.model.heads import MacroHead, MicroHead, ValueHead
from alphacraft.model.policy import AlphacraftPolicy


BATCH = 2
EMBED = 256


class TestSpatialEncoder:
    def test_output_shape(self) -> None:
        encoder = SpatialEncoder(in_channels=32, embed_dim=EMBED)
        x = torch.randn(BATCH, 32, 64, 64)
        out = encoder(x)
        assert out.shape == (BATCH, EMBED)

    def test_gradient_flows(self) -> None:
        encoder = SpatialEncoder(in_channels=32, embed_dim=EMBED)
        x = torch.randn(BATCH, 32, 64, 64)
        out = encoder(x)
        out.sum().backward()
        assert all(p.grad is not None for p in encoder.parameters())


class TestEntityEncoder:
    def test_output_shape(self) -> None:
        encoder = EntityEncoder(unit_features=64, embed_dim=EMBED)
        x = torch.randn(BATCH, 200, 64)
        mask = torch.zeros(BATCH, 200, dtype=torch.bool)
        mask[:, 50:] = True  # Last 150 are padding
        pooled, per_entity = encoder(x, mask)
        assert pooled.shape == (BATCH, EMBED)
        assert per_entity.shape == (BATCH, 200, EMBED)


class TestTemporalCore:
    def test_output_shape(self) -> None:
        core = TemporalCore(embed_dim=EMBED, num_layers=2, max_seq_len=64)
        x = torch.randn(BATCH, 32, EMBED)
        out = core(x)
        assert out.shape == (BATCH, EMBED)


class TestHeads:
    def test_macro_head_shape(self) -> None:
        head = MacroHead(embed_dim=EMBED, num_actions=128)
        x = torch.randn(BATCH, EMBED)
        out = head(x)
        assert out.shape == (BATCH, 128)

    def test_micro_head_shape(self) -> None:
        head = MicroHead(embed_dim=EMBED, num_commands=16, map_size=64)
        x = torch.randn(BATCH, EMBED)
        entities = torch.randn(BATCH, 200, EMBED)
        out = head(x, entities)
        assert out["command"].shape == (BATCH, 16)
        assert out["position"].shape == (BATCH, 64 * 64)
        assert out["target"].shape == (BATCH, 200)

    def test_value_head_shape(self) -> None:
        head = ValueHead(embed_dim=EMBED)
        x = torch.randn(BATCH, EMBED)
        out = head(x)
        assert out.shape == (BATCH, 1)


class TestEloTracker:
    def test_rating_update(self) -> None:
        from alphacraft.eval.metrics import EloTracker

        tracker = EloTracker()
        tracker.update("alphacraft", "opponent_a", a_won=True)
        assert tracker.ratings["alphacraft"] > 1200.0
        assert tracker.ratings["opponent_a"] < 1200.0

    def test_expected_score_symmetric(self) -> None:
        from alphacraft.eval.metrics import EloTracker

        tracker = EloTracker()
        e = tracker.expected_score(1200.0, 1200.0)
        assert abs(e - 0.5) < 1e-6
