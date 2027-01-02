"""Chain-linked return of a portfolio sleeve, from the equity rows of its session marks.

The portfolio runner journals one equity row per book at every session mark (`symbol`,
`equity`, `cash`, `position`, `session`, `sleeve_capital`). The dashboard
(`hft.trading.status`) and the paper report (`scripts/paper_report.py`) both report a
sleeve's percent with this module, so the two never disagree.

Definition. The return between two consecutive marks of a sleeve is

    r = (P_now - P_before) / max(capital_before, held_before)

and the percent is `prod(1 + r) - 1`. `P` is the sleeve's cumulative profit at the mark
(the books' summed equity minus their starting cash; the starting cash cancels in the
difference, so the summed equity is enough), `capital` the sleeve's allocator capital saved
at that mark (applied weight x total budget) and `held` the marked value of what the books
hold (equity minus cash per book, when the rows carry cash; else the capital). Dividing by
the previous mark's denominator makes a weekly reweight neither a gain nor a loss. This is
the construction of the multi-day guard's return index in
`hft.trading.portfolio_runner.PortfolioRunner._observe_multiday`, which also lets the
index stand still while a sleeve has neither capital nor holdings.

Limits, all reported as unavailable (`None`) rather than as zero: fewer than two marks, no
link with a positive denominator, or consecutive marks over different sets of books. A
defunded sleeve writes one closing mark once its exits have filled (`closing: true`, in the
session of the last exit send), so its exit link and costs are measured; after that it is
flat and unfunded, writes no mark, and its index stands still until it is funded again.
`PortfolioRunner._paper_returns` uses the same denominator for the allocator's evidence.

Several sleeves (the portfolio): each sleeve's links end at the session of their later mark;
the portfolio return of a session is the summed profit of the links ending there over their
summed denominators, chained in session order.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise


@dataclass(frozen=True)
class SleeveMark:
    """One sleeve at one session mark, summed over its books."""

    session: str
    capital: Decimal
    equity: Decimal
    held: Decimal | None  # None when a row has no cash: the denominator is the capital then
    books: frozenset[str]

    @property
    def base(self) -> Decimal:
        """The denominator of the link that starts at this mark."""
        return max(self.capital, self.held if self.held is not None else self.capital)


def sleeve_marks(rows: Iterable[Mapping]) -> list[SleeveMark]:
    """Marks of ONE sleeve in session order from its books' mark rows.

    A row repeated by a restart (same session and symbol) counts once, the last one winning.
    Rows need `session`, `symbol`, `equity` and `sleeve_capital`; `cash` is optional.
    """
    latest: dict[tuple[str, str], Mapping] = {}
    for row in rows:
        latest[(str(row["session"]), str(row["symbol"]))] = row
    by_session: dict[str, list[Mapping]] = {}
    for (session, _), row in latest.items():
        by_session.setdefault(session, []).append(row)
    marks = []
    for session in sorted(by_session):
        books = by_session[session]
        held = None
        if all("cash" in b for b in books):
            held = sum(
                (Decimal(str(b["equity"])) - Decimal(str(b["cash"])) for b in books), Decimal(0)
            )
        marks.append(
            SleeveMark(
                session,
                Decimal(str(books[-1]["sleeve_capital"])),
                sum((Decimal(str(b["equity"])) for b in books), Decimal(0)),
                held,
                frozenset(str(b["symbol"]) for b in books),
            )
        )
    return marks


def chained_return(*sleeves: list[SleeveMark], month: str | None = None) -> Decimal | None:
    """The chain-linked return of one sleeve, or of several together; None if unavailable.

    `month` ("YYYY-MM") keeps only the links that end in that month.
    """
    links: dict[str, list[Decimal]] = {}  # end session -> [profit, denominator]
    for marks in sleeves:
        for before, now in pairwise(marks):
            if before.base <= 0:
                continue  # neither capital nor holdings: the index stands still
            if before.books != now.books:
                return None
            link = links.setdefault(now.session, [Decimal(0), Decimal(0)])
            link[0] += now.equity - before.equity
            link[1] += before.base
    index, found = Decimal(1), False
    for session in sorted(links):
        if month is not None and not session.startswith(month):
            continue
        profit, base = links[session]
        index *= 1 + profit / base
        found = True
    return index - 1 if found else None
