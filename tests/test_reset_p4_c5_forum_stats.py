from __future__ import annotations

from pathlib import Path

from scripts.reset_p4_c5_forum_stats import _read_columns, adult_marker, clean_html


def test_clean_html_strips_markup_and_decodes_entities() -> None:
    assert clean_html("<p>Hello &amp; <strong>world</strong></p>") == "Hello & world"


def test_adult_marker_uses_filename_or_title() -> None:
    assert not adult_marker(Path("elliquiy-nonadult.parquet"), "A quiet story")
    assert adult_marker(Path("darknest-fantasy-erotica-rp.parquet"), "A quiet story")
    assert adult_marker(Path("forum.parquet"), "NSFW roleplay")
    assert not adult_marker(Path("forum.parquet"), "A quiet story")


def test_read_columns_derives_thread_from_message_href(tmp_path: Path) -> None:
    import pandas as pd

    path = tmp_path / "forum.parquet"
    pd.DataFrame(
        {
            "thread_title": ["A"],
            "message_href": ["https://example.test/threads/one/post-2"],
            "message_username": ["u"],
            "message": ["hello"],
        }
    ).to_parquet(path, index=False)
    frame = _read_columns(path, ["thread_href", "thread_title", "message", "message_href"])
    assert frame.iloc[0]["thread_key"] == "https://example.test/threads/one"


def test_read_columns_normalizes_message_body(tmp_path: Path) -> None:
    import pandas as pd

    path = tmp_path / "forum.parquet"
    pd.DataFrame(
        {
            "thread_href": ["thread"],
            "thread_title": ["A"],
            "message_username": ["u"],
            "message_body": ["hello"],
        }
    ).to_parquet(path, index=False)
    frame = _read_columns(path, ["thread_href", "thread_title", "message"])
    assert frame.iloc[0]["message"] == "hello"
