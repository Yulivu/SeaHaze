from __future__ import annotations

import numpy as np

from seahaze.reset.realism import embedding_authenticity_auc


def test_embedding_classifier_separates_shifted_groups():
    rng = np.random.default_rng(1)
    real = rng.normal(1.0, 0.1, size=(30, 4))
    generated = rng.normal(-1.0, 0.1, size=(30, 4))
    report = embedding_authenticity_auc(real, generated, test_fraction=0.33, seed=7)
    assert report["auc"] > 0.95
    assert report["train_items"] + report["test_items"] == 60
