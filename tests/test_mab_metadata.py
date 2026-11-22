from __future__ import annotations

import numpy as np
import pandas as pd

from seahaze.data import load_mab_records, shortest_single_hop_mab


def test_mab_null_question_types(tmp_path):
    path = tmp_path / "conflict.parquet"
    pd.DataFrame(
        [
            {
                "context": "old answer\nnew answer",
                "questions": ["What is the answer?"],
                "answers": [["new answer"]],
                "metadata": {
                    "question_types": None,
                    "qa_pair_ids": None,
                },
            }
        ]
    ).to_parquet(path)
    records = load_mab_records(path)
    assert len(records) == 1
    assert records[0].question_type == ""
    assert records[0].source_id == "0-0"


def test_mab_numpy_metadata_fields(tmp_path):
    path = tmp_path / "conflict.parquet"
    pd.DataFrame(
        [
            {
                "context": "old answer\nnew answer",
                "questions": ["What is the answer?"],
                "answers": [["new answer"]],
                "metadata": {
                    "question_types": np.asarray(["single-hop"]),
                    "qa_pair_ids": np.asarray(["qa-1"]),
                    "source": "factconsolidation_sh_6k",
                },
            }
        ]
    ).to_parquet(path)
    records = load_mab_records(path)
    assert records[0].question_type == "single-hop"
    assert records[0].source_id == "qa-1"
    assert records[0].source == "factconsolidation_sh_6k"
    assert shortest_single_hop_mab(records, lambda text: len(text.split())) == records
