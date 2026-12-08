from __future__ import annotations

from pathlib import Path

from scripts.reset_p4_c5_forum_stats import adult_marker, clean_html


def test_clean_html_strips_markup_and_decodes_entities() -> None:
    assert clean_html("<p>Hello &amp; <strong>world</strong></p>") == "Hello & world"


def test_adult_marker_uses_filename_or_title() -> None:
    assert not adult_marker(Path("elliquiy-nonadult.parquet"), "A quiet story")
    assert adult_marker(Path("darknest-fantasy-erotica-rp.parquet"), "A quiet story")
    assert adult_marker(Path("forum.parquet"), "NSFW roleplay")
    assert not adult_marker(Path("forum.parquet"), "A quiet story")
