import torch

from scripts.s31_version import version_sub


def test_port_reference_attention_identity_and_infinite_ratio() -> None:
    attention = torch.tensor([[[[0.2, 0.3, 0.5]]]], dtype=torch.float32)
    assert torch.equal(version_sub(attention, [], r=float("inf"), g=1.0), attention)
    links = [
        {
            "old": torch.tensor([0]),
            "new": torch.tensor([1]),
            "r": float("inf"),
        }
    ]
    result = version_sub(attention, links, r=float("inf"), g=1.0)
    expected = torch.tensor([[[[0.0, 0.5, 0.5]]]], dtype=torch.float32)
    assert torch.allclose(result, expected, atol=1e-6)
