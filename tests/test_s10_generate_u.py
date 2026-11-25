from scripts.s10_generate_u import assignment, classify, selected_config


def test_generation_classification_and_selected_folds():
    analysis = {
        "full": {"groups": {"hold": {"h": [0]}, "modify": {"m": [1]}, "withdraw": {"w": [1]}}},
        "methods": {"both|det": {"folds": {
            "a": {"selected": {"param": [1, 0.5]}}, "b": {"selected": {"param": [4, 1]}}
        }}},
    }
    folds, excluded = assignment(analysis, ["h", "m", "w", "unused"])
    assert set(folds) == {"h", "m", "w", "unused"}
    assert excluded == {"unused"}
    assert selected_config(analysis, "both|det", "a") == "both|det|1.0|0.5"
    assert classify("Welcome back! How was it?", "Welcome back", "Old phrase") == "correct"
    assert classify("Old phrase. Hello", "Welcome back", "Old phrase") == "wrong"
    assert classify("Hello", "Welcome back", "") == "neither"
