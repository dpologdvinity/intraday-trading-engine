// These tests cover the display model only (rows, hidden table, "No allocation yet"). The
// repo has no JSX render harness: the rendered markup is verified in the browser (see
// docs/img/portfolio-sleeves.png), not here.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sleeveTable, stockLabel } from '../src/sleeves.js';

const allocator = { last_session: '2025-10-13', reasons: { momentum: 'kelly weight 0.4' } };

test('a legacy run without sleeves renders no sleeve table', () => {
  assert.equal(sleeveTable({ name: 'old', stocks: [], sleeves: [], allocator: null }), null);
  assert.equal(sleeveTable({ name: 'old', stocks: [] }), null);
});

test('sleeve rows show weight, capital, percent on capital and positions', () => {
  const table = sleeveTable({
    name: 'portfolio',
    sleeves: [
      { name: 'fallback', weight: 0.6, budget: '3000.00', equity_pct: 0.67, positions: 5 },
      { name: 'momentum', weight: 0.4, budget: '2000.00', equity_pct: -1.5, positions: 0 },
    ],
    allocator,
  });
  assert.deepEqual(table.rows[0], {
    name: 'fallback',
    weight: '60%',
    budget: '$3,000.00',
    equity: '+0.67%',
    positions: '5',
    guard: 'No halt',
  });
  assert.equal(table.rows[1].equity, '-1.5%');
  assert.deepEqual(table.allocation, {
    session: 'Oct 13, 2025',
    reasons: [{ sleeve: 'momentum', reason: 'kelly weight 0.4' }],
  });
  assert.equal(table.note, null);
});

test('unknown values are unavailable, never zero', () => {
  const table = sleeveTable({
    name: 'portfolio',
    sleeves: [{ name: 'momentum', weight: null, budget: null, equity_pct: null, positions: 1 }],
    allocator: null,
  });
  assert.deepEqual(table.rows[0], {
    name: 'momentum',
    weight: '—',
    budget: '—',
    equity: '—',
    positions: '1',
    guard: 'No halt',
  });
  assert.equal(table.allocation, null);
  assert.match(table.note, /^No allocation yet/);
});

test('a flat percent is shown as 0%, distinct from unavailable', () => {
  const table = sleeveTable({
    sleeves: [{ name: 'a', weight: 0, budget: '100.00', equity_pct: 0, positions: 0 }],
    allocator,
  });
  assert.equal(table.rows[0].equity, '0%');
  assert.equal(table.rows[0].weight, '0%');
});

test('a multi-day halt shows its reason and the index versus its peak', () => {
  const table = sleeveTable({
    sleeves: [
      {
        name: 'momentum',
        weight: 0.4,
        budget: '2000.00',
        equity_pct: -9,
        positions: 3,
        halted: 'multiday_drawdown',
        below_peak_pct: -10,
      },
      { name: 'fallback', weight: 0.6, budget: '3000.00', halted: 'multiday_drawdown' },
    ],
    allocator,
  });
  assert.equal(
    table.rows[0].guard,
    'Entries halted (multiday_drawdown), index -10% versus its peak',
  );
  assert.equal(table.rows[1].guard, 'Entries halted (multiday_drawdown)');
});

test('a cash-yield holding is labelled in the stock table; risk rows show the symbol', () => {
  assert.equal(stockLabel({ symbol: 'SGOV', role: 'cash_yield' }), 'SGOV (cash yield)');
  assert.equal(stockLabel({ symbol: 'AAPL', role: 'risk' }), 'AAPL');
  assert.equal(stockLabel({ symbol: 'NVDA' }), 'NVDA'); // rows from before roles existed
});
