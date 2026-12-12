import pytest

from scripts.reset_dev3_qwen_vote_bridge import destination_config


def test_gpu_allocation_migration_preserves_original_config():
    original = {"family": "qwen", "physical_gpu": "1", "jobs_digest_private": "abc"}
    result = destination_config(original)
    assert result == {"family": "qwen", "physical_gpu": "0", "jobs_digest_private": "abc"}
    assert original["physical_gpu"] == "1"
    with pytest.raises(ValueError):
        destination_config({"family": "gemma", "physical_gpu": "1"})
