from scripts.reset_p3_s11b import CONDITIONS


def test_s11b_grid_has_g_and_protection_cross_product():
    assert set(CONDITIONS.values()) == {
        (1, True),
        (1, False),
        (16, True),
        (16, False),
    }
