import pytest

from seahaze.reset.p13_sa import salience_attention, spotlight_attention

torch = pytest.importorskip("torch")


def masks():
    return {"current": [0, 0, 0, 1, 0, 0], "user": [0, 1, 1, 1, 1, 0],
            "visible": [1, 1, 1, 1, 1, 1]}


def link(p=1):
    return {"old": [0, 1, 0, 0, 0, 0], "change": [0, 0, 1, 0, 0, 0], "p": p}


def test_empty_zero_weight_and_conservation():
    values = torch.tensor([[0.40, 0.10, 0.10, 0.30, 0.05, 0.05]])
    assert torch.equal(salience_attention(values, [], variant="SA-1", **masks()), values)
    assert torch.equal(salience_attention(values, [link(0)], variant="SA-1", **masks()), values)
    result = salience_attention(values, [link()], variant="SA-1", **masks())
    assert torch.allclose(result.sum(-1), torch.ones(1), atol=1e-6)
    assert result[0, 1] == 0
    assert result[0, 2] == pytest.approx(0.30)
    assert result[0, 3] == values[0, 3] and result[0, 4] == values[0, 4]


def test_no_current_attention_disables_floor_and_gate_limits_sa2():
    value = torch.tensor([[0.70, 0.05, 0.05, 0, 0.10, 0.10]])
    result = salience_attention(value, [link()], variant="SA-1", **masks())
    assert result[0, 0] == value[0, 0] and result[0, 5] == value[0, 5]
    gated = torch.tensor([[0.30, 0.01, 0.01, 0.50, 0.08, 0.10]])
    result = salience_attention(gated, [link()], variant="SA-2", **masks())
    assert result[0, 2] == pytest.approx(0.02)
    assert result[0, 0] == gated[0, 0]


def test_undefined_zero_mass_and_overlaps_fail_closed():
    row = torch.tensor([[0.5, 0.0, 0.0, 0.3, 0.1, 0.1]])
    with pytest.raises(ValueError, match="undefined"):
        salience_attention(row, [link()], variant="SA-1", **masks())
    with pytest.raises(ValueError, match="overlap"):
        salience_attention(row, [link(), link()], variant="SA-1", **masks())


def test_zero_change_mass_uses_uniform_visible_tokens():
    row = torch.tensor([[0.30, 0.20, 0.0, 0.30, 0.0, 0.20]])
    change = {"old": [0, 1, 0, 0, 0, 0], "change": [0, 0, 1, 0, 1, 0], "p": 1}
    result = salience_attention(row, [change], variant="SA-1", **masks())
    assert result[0, 2] == pytest.approx(0.15)
    assert result[0, 4] == pytest.approx(0.15)
    assert result.sum() == pytest.approx(1.0)


def test_multiple_independent_links_conserve_rows():
    row = torch.tensor([[0.25, 0.10, 0.08, 0.25, 0.04, 0.05, 0.13, 0.10]])
    first = {"old": [0, 1, 0, 0, 0, 0, 0, 0], "change": [0, 0, 1, 0, 0, 0, 0, 0], "p": 1}
    second = {"old": [0, 0, 0, 0, 1, 0, 0, 0], "change": [0, 0, 0, 0, 0, 1, 0, 0], "p": 0.5}
    result = salience_attention(row, [first, second], current=[0, 0, 0, 1, 0, 0, 0, 0],
                                user=[0, 1, 1, 1, 1, 1, 1, 0], visible=[1] * 8, variant="SA-1")
    assert result.sum() == pytest.approx(1.0)
    assert result[0, 3] == row[0, 3] and result[0, 6] == row[0, 6]
    assert result[0, 4] == pytest.approx(0.02)


def test_spotlight_logit_boost_and_zero_mass():
    row = torch.tensor([[0.8, 0.1, 0.1]])
    result = spotlight_attention(row, [0, 1, 0], 0.2)
    assert result[0, 1] == pytest.approx(0.2 / 1.1)
    assert result.sum() == pytest.approx(1.0)
    assert torch.equal(spotlight_attention(row, [0, 1, 0], 0.1), row)
    with pytest.raises(ValueError, match="zero"):
        spotlight_attention(torch.tensor([[1.0, 0.0]]), [0, 1], 0.2)


def test_floor_never_takes_more_than_ninety_percent_of_remainder():
    row = torch.tensor([[0.05, 0.01, 0.01, 0.80, 0.08, 0.05]])
    result = salience_attention(row, [link()], variant="SA-1", **masks())
    assert result[0, 0] + result[0, 5] == pytest.approx(0.01)
    assert result[0, 2] == pytest.approx(0.11)
    assert result.sum() == pytest.approx(1.0)
