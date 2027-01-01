import { currency, percent, sessionDate } from './format.js';

const signed = new Intl.NumberFormat('en-US', {
  style: 'percent',
  maximumFractionDigits: 2,
  signDisplay: 'exceptZero',
});

const UNAVAILABLE = '—';

const finite = (value) => typeof value === 'number' && Number.isFinite(value);

/**
 * Label of a stock row of /api/trading. A row with `role` "cash_yield" is the book of a
 * sleeve's `cash_symbol`: idle sleeve capital held in a Treasury bill ETF, not a risk
 * position, so its symbol carries "(cash yield)". Every other row shows the symbol.
 */
export function stockLabel(stock) {
  return stock.role === 'cash_yield' ? `${stock.symbol} (cash yield)` : stock.symbol;
}

/**
 * Display model of the "Sleeves" table of one paper-trading run, or null for a run without
 * sleeves (a legacy single-strategy run). Values come from /api/trading as recorded: a
 * missing weight, capital or percent stays unavailable instead of becoming zero.
 *
 * `equity_pct` is the sleeve's chain-linked return on its own capital in percent points
 * (see hft/trading/sleeve_return.py); `weight` is a fraction. `halted` is the multi-day
 * guard's halt reason (null when entries are open) and `below_peak_pct` the sleeve's
 * return index versus the peak the halt began at, in percent points. A halt blocks only
 * the sleeve's new entries; exits and trims still run.
 */
function guardText(sleeve) {
  if (!sleeve.halted) return 'No halt';
  const below = finite(sleeve.below_peak_pct)
    ? `, index ${signed.format(sleeve.below_peak_pct / 100)} versus its peak`
    : '';
  return `Entries halted (${sleeve.halted})${below}`;
}

export function sleeveTable(run) {
  const sleeves = run && Array.isArray(run.sleeves) ? run.sleeves : [];
  if (sleeves.length === 0) return null;
  const rows = sleeves.map((sleeve) => ({
    name: sleeve.name,
    weight: finite(sleeve.weight) ? percent(sleeve.weight) : UNAVAILABLE,
    budget:
      sleeve.budget !== null && Number.isFinite(Number(sleeve.budget))
        ? currency(Number(sleeve.budget), 2)
        : UNAVAILABLE,
    equity: finite(sleeve.equity_pct) ? signed.format(sleeve.equity_pct / 100) : UNAVAILABLE,
    positions: finite(sleeve.positions) ? String(sleeve.positions) : UNAVAILABLE,
    guard: guardText(sleeve),
  }));
  const allocator = run.allocator;
  const allocation = allocator
    ? {
        session: sessionDate(allocator.last_session, {
          month: 'short',
          day: 'numeric',
          year: 'numeric',
        }),
        reasons: Object.entries(allocator.reasons || {})
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([sleeve, reason]) => ({ sleeve, reason: String(reason) })),
      }
    : null;
  return {
    rows,
    allocation,
    note: allocation
      ? null
      : 'No allocation yet. The allocator has not logged a decision for this run.',
  };
}
