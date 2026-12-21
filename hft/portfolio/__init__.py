"""Portfolio core: sleeves (strategy modules), an allocator and a daily backtester.

A sleeve turns daily bars into target weights; the allocator and backtester (later
modules) size, cost and evaluate them. Nothing here reads reserved final-test prices.
"""
