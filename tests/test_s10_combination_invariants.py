import torch

from seahaze.contrast import combine


def test_zero_parameters_and_identical_contexts_reproduce_full():
    torch.manual_seed(2)
    full = torch.randn(3, 11).log_softmax(-1)
    other = torch.randn(3, 11).log_softmax(-1)
    zero = [
        ("amp|det|0.0", {"full": full, "noupd_det": other}),
        ("sub|det|0.0", {"full": full, "noold_det": other}),
        ("both|det|0.0|0.0", {"full": full, "noupd_det": other, "noold_det": other}),
    ]
    same = [
        ("amp|det|8.0", {"full": full, "noupd_det": full}),
        ("sub|det|2.0", {"full": full, "noold_det": full}),
        ("both|det|4.0|1.0", {"full": full, "noupd_det": full, "noold_det": full}),
        ("ada|det|16.0", {"full": full, "noupd_det": full}),
    ]
    for name, contexts in zero + same:
        assert torch.allclose(combine(name, contexts), full, atol=1e-5, rtol=0)
