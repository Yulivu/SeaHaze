from scripts import s20_d2_auc


def test_pairwise_auc_handles_ties():
    assert s20_d2_auc._auc([0.9, 0.7], [0.1, 0.7]) == 0.875
