import pytest
import torch

from scripts.reset_p13_hf_logits import HFNextLogits


class FakeModel:
    def __call__(self, *, input_ids, use_cache, logits_to_keep):
        assert use_cache is False and logits_to_keep == 1
        result = type("Output", (), {})()
        result.logits = torch.arange(8).reshape(1, 1, 8).float() + input_ids.sum()
        return result

    def generate(self, *args, **kwargs):
        raise AssertionError("forward reader must not generate")


def test_direct_forward_reads_choice_logits_without_generation():
    reader = HFNextLogits(FakeModel(), torch, device="cpu")
    assert reader.read_next_logits([{"prompt_token_ids": [1, 2], "choice_token_ids": [1, 7]}]) == [
        {1: 4.0, 7: 10.0}]


@pytest.mark.parametrize("ids,choices", [([], [1]), ([1], []), ([1], [1, 1]), ([1], [8]), ([True], [1])])
def test_invalid_requests_fail(ids, choices):
    reader = HFNextLogits(FakeModel(), torch, device="cpu")
    with pytest.raises(ValueError):
        reader.read_next_logits([{"prompt_token_ids": ids, "choice_token_ids": choices}])
