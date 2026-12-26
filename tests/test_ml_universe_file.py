"""read_symbol_file: the broad-universe ticker list reader."""

import pytest

from hft.ml.universe import read_symbol_file


def test_reads_skips_comments_uppercases_and_dedupes(tmp_path):
    path = tmp_path / "s.txt"
    path.write_text("# header\n\n aapl \nMSFT\n  # note\nAAPL\nBRK.B\n")
    assert read_symbol_file(path) == ("AAPL", "MSFT", "BRK.B")


@pytest.mark.parametrize("bad", ["TOOLONGX", "AA PL", "A1", "AAPL,MSFT", "../x"])
def test_rejects_malformed_tickers(tmp_path, bad):
    path = tmp_path / "s.txt"
    path.write_text(f"AAPL\n{bad}\n")
    with pytest.raises(ValueError, match=r"s\.txt:2"):
        read_symbol_file(path)


def test_the_committed_sp500_list_is_valid():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "configs" / "sp500-2026-12-26.txt"
    assert len(read_symbol_file(path)) == 493
