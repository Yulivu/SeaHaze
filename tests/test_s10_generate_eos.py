from seahaze.contrast import generation_eos_ids


def test_unregistered_end_marker_does_not_stop_generation():
    class Tokenizer:
        eos_token_id = 2
        all_special_tokens = ["<|im_end|>"]

        def convert_tokens_to_ids(self, value):
            return {"<|im_end|>": 2, "<|endoftext|>": 4, "</s>": 5}[value]

    assert generation_eos_ids(Tokenizer()) == {2}
