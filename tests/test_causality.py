"""No look-ahead: output at bar t must not change when bars after t are removed."""

from __future__ import annotations

import numpy as np
import pytest

import pyvsmc as smc


def _ohlc(n: int = 300, seed: int = 7) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 1, n)
    return open_, high, low, close


def _assert_equal(a: np.ndarray, b: np.ndarray, name: str, t: int) -> None:
    assert np.array_equal(a, b, equal_nan=True), f"{name} at bar {t} uses future data"


@pytest.mark.parametrize("window_size", [1, 2, 3])
def test_structure_is_causal(window_size: int) -> None:
    _, h, lo, c = _ohlc()
    full = smc.detect_structure(h, lo, c, window_size=window_size)
    for t in range(2 * window_size + 1, len(c)):
        part = smc.detect_structure(h[: t + 1], lo[: t + 1], c[: t + 1], window_size=window_size)
        for f in ("bos_bullish", "bos_bearish", "choch_bullish", "choch_bearish", "bos_level", "choch_level", "trend"):
            _assert_equal(getattr(full, f)[t], getattr(part, f)[t], f, t)


@pytest.mark.parametrize("window_size", [1, 2, 3])
def test_zones_are_causal(window_size: int) -> None:
    _, h, lo, c = _ohlc()
    full = smc.detect_zones(h, lo, c, window_size=window_size)
    for t in range(1, len(c)):
        part = smc.detect_zones(h[: t + 1], lo[: t + 1], c[: t + 1], window_size=window_size)
        for f in ("premium", "discount", "equilibrium", "range_high", "range_low", "in_ote"):
            _assert_equal(getattr(full, f)[t], getattr(part, f)[t], f, t)


@pytest.mark.parametrize("window_size", [1, 2])
def test_equal_swing_levels_are_causal(window_size: int) -> None:
    _, h, lo, c = _ohlc()
    full = smc.detect_liquidity(h, lo, c, window_size=window_size, equal_threshold=0.01)
    for t in range(1, len(c)):
        part = smc.detect_liquidity(h[: t + 1], lo[: t + 1], c[: t + 1], window_size=window_size, equal_threshold=0.01)
        for f in ("equal_swing_high", "equal_swing_low"):
            _assert_equal(getattr(full, f)[t], getattr(part, f)[t], f, t)


def test_order_blocks_are_causal() -> None:
    o, h, lo, c = _ohlc()
    full = smc.detect_order_blocks(o, h, lo, c, lookback=5)
    for t in range(5, len(c)):
        part = smc.detect_order_blocks(o[: t + 1], h[: t + 1], lo[: t + 1], c[: t + 1], lookback=5)
        # An OB anchor is placed at a past candle when the impulse appears, so compare
        # the set of OBs known by bar t (anchors <= t) in both runs restricted to prefix.
        _assert_equal(full.bullish_ob[: t + 1] & part.bullish_ob, part.bullish_ob, "bullish_ob", t)
