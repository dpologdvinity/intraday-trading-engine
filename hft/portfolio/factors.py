"""Point-in-time fundamental factor source for sleeves.

`FactorSource` wraps per-symbol fiscal tables (`hft.ml.fundamentals.FiscalYear`) and serves
`(dates, symbols)` factor matrices through `factor_matrix`, so a filing is first visible on
the second session after its filing date and a stale fiscal year yields NaN. It reads no
prices and no network; tables come from the cached SEC companyfacts files or from the
`fiscal-tables.json` written by `scripts/fundamentals_factors.py extract`.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..ml.earnings_sue import read_companyfacts
from ..ml.fundamentals import FiscalYear, annual_facts, factor_matrix, fiscal_table


class FactorSource:
    """Fiscal tables by symbol with a point-in-time factor matrix builder."""

    def __init__(self, tables: Mapping[str, list[FiscalYear]]):
        self.tables: dict[str, list[FiscalYear]] = dict(tables)

    def matrix(self, dates: np.ndarray, symbols: tuple[str, ...], factor: str) -> np.ndarray:
        """`(len(dates), len(symbols))` values of `factor`; NaN where nothing usable exists."""
        return factor_matrix(self.tables, symbols, dates, factor)

    @classmethod
    def from_cache(
        cls, earnings_root: Path, symbols: Sequence[str], ciks: Mapping[str, int]
    ) -> "FactorSource":
        """Tables from the checksummed companyfacts cache under `earnings_root`.

        A symbol without a known CIK or without a cached file gets no table (its column is
        NaN). A corrupt cache raises `ValueError` from `read_companyfacts`.
        """
        tables: dict[str, list[FiscalYear]] = {}
        for symbol in symbols:
            cik = ciks.get(symbol)
            if cik is None:
                continue
            try:
                payload = read_companyfacts(earnings_root, cik)
            except FileNotFoundError:
                continue
            tables[symbol] = fiscal_table(annual_facts(payload))
        return cls(tables)

    @classmethod
    def from_json(cls, path: Path) -> "FactorSource":
        """Tables from the `fiscal-tables.json` layout of `fundamentals_factors.py extract`."""
        raw = json.loads(Path(path).read_text())
        return cls({s: [FiscalYear(**row) for row in rows] for s, rows in raw.items()})
