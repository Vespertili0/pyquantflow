"""Causal event-to-bar signal projection and execution adapter for ``backtesting.py``."""

from typing import Any

import numpy as np
import pandas as pd
from backtesting import Strategy

from ..core.dataset import LabelSchema
from ..core.panel import normalise_utc_index, normalise_utc_timestamps


def project_signals_to_bars(
    continuous_ohlcv: pd.DataFrame,
    event_signals: pd.DataFrame | pd.Series,
    *,
    label_schema: LabelSchema | str = LabelSchema.BINARY,
    decision_col: str = "final_decision",
    proba_col: str = "secondary_proba",
    t1_col: str | None = "t1",
    tp_col: str | None = None,
    sl_col: str | None = None,
    tolerance: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """
    Project sparse event-indexed ML signals causally onto continuous OHLCV bars.

    Each event at timestamp ``t_e`` is projected onto the earliest continuous bar
    ``t_b >= t_e`` (never backwards onto ``t_b < t_e``), preventing lookahead bias.
    Non-event bars are filled with ``LabelSchema.neutral_value`` for ``decision_col``
    and ``NaN`` / ``NaT`` for auxiliary signal columns.

    Neither ``continuous_ohlcv`` nor ``event_signals`` is mutated.

    Parameters
    ----------
    continuous_ohlcv : pd.DataFrame
        Continuous OHLCV DataFrame indexed by timestamps.
    event_signals : pd.DataFrame or pd.Series
        Sparse event DataFrame (e.g. from
        ``PrimarySecondaryClassifier.transform()``) or Series of decisions.
    label_schema : LabelSchema or str, default LabelSchema.BINARY
        ``LabelSchema`` governing neutral and actionable values.
    decision_col : str, default "final_decision"
        Column name containing discrete trading decisions.
    proba_col : str, default "secondary_proba"
        Optional column name containing secondary meta-probabilities.
    t1_col : str or None, default "t1"
        Optional column name containing vertical-barrier timestamps.
    tp_col : str or None, default None
        Optional column name containing per-event take-profit prices/fractions.
    sl_col : str or None, default None
        Optional column name containing per-event stop-loss prices/fractions.
    tolerance : pd.Timedelta or None, default None
        Optional maximum forward delay ``t_b - t_e`` allowed when snapping an
        off-grid event timestamp to the next continuous bar.

    Returns
    -------
    pd.DataFrame
        A new UTC-indexed DataFrame containing all columns of
        ``continuous_ohlcv`` plus the causally projected signal columns.

    Raises
    ------
    TypeError
        If ``continuous_ohlcv`` or ``event_signals`` lacks a datetime-compatible
        index.
    ValueError
        If ``decision_col`` is absent from ``event_signals``.
    """
    schema = LabelSchema(label_schema)
    ohlcv = normalise_utc_index(continuous_ohlcv.copy()).sort_index()
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise TypeError("continuous_ohlcv must have a datetime-compatible index.")

    if isinstance(event_signals, pd.Series):
        events_df = event_signals.to_frame(name=decision_col).copy()
    else:
        events_df = event_signals.copy()

    events_df = normalise_utc_index(events_df).sort_index()
    if not isinstance(events_df.index, pd.DatetimeIndex):
        raise TypeError("event_signals must have a datetime-compatible index.")

    if decision_col not in events_df.columns:
        raise ValueError(
            f"Decision column '{decision_col}' not found in event_signals."
        )

    bar_index = ohlcv.index
    n_bars = len(bar_index)

    decisions = np.full(n_bars, schema.neutral_value, dtype=float)
    has_proba = proba_col is not None and proba_col in events_df.columns
    probas = np.full(n_bars, np.nan, dtype=float) if has_proba else None

    has_t1 = t1_col is not None and t1_col in events_df.columns
    t1_values = (
        pd.Series(pd.NaT, index=bar_index, dtype="datetime64[ns, UTC]")
        if has_t1
        else None
    )
    normalised_event_t1 = (
        normalise_utc_timestamps(events_df[t1_col]).dt.as_unit("ns") if has_t1 else None
    )

    has_tp = tp_col is not None and tp_col in events_df.columns
    tp_values = np.full(n_bars, np.nan, dtype=float) if has_tp else None

    has_sl = sl_col is not None and sl_col in events_df.columns
    sl_values = np.full(n_bars, np.nan, dtype=float) if has_sl else None

    bar_ns = bar_index.as_unit("ns").asi8
    event_ns = events_df.index.as_unit("ns").asi8
    # Causal projection: map each event t_e to earliest bar t_b >= t_e
    positions = np.searchsorted(bar_ns, event_ns, side="left")
    tol_ns = int(tolerance.as_unit("ns").value) if tolerance is not None else None

    event_decisions = events_df[decision_col].to_numpy()
    event_probas = events_df[proba_col].to_numpy() if has_proba else None
    event_tps = events_df[tp_col].to_numpy() if has_tp else None
    event_sls = events_df[sl_col].to_numpy() if has_sl else None

    for i, pos in enumerate(positions):
        if pos >= n_bars:
            # Event occurs after the final historical bar; cannot execute
            continue
        if tol_ns is not None and (bar_ns[pos] - event_ns[i]) > tol_ns:
            continue

        val = event_decisions[i]
        if pd.notna(val):
            decisions[pos] = float(val)
        if probas is not None and event_probas is not None:
            probas[pos] = (
                float(event_probas[i]) if pd.notna(event_probas[i]) else np.nan
            )
        if t1_values is not None and normalised_event_t1 is not None:
            t1_values.iloc[pos] = normalised_event_t1.iloc[i]
        if tp_values is not None and event_tps is not None:
            tp_values[pos] = float(event_tps[i]) if pd.notna(event_tps[i]) else np.nan
        if sl_values is not None and event_sls is not None:
            sl_values[pos] = float(event_sls[i]) if pd.notna(event_sls[i]) else np.nan

    # Cast decisions to integer if all values are integral
    if np.all(np.isfinite(decisions)) and np.all(np.floor(decisions) == decisions):
        ohlcv[decision_col] = decisions.astype(int)
    else:
        ohlcv[decision_col] = decisions

    if probas is not None:
        ohlcv[proba_col] = probas
    if t1_values is not None and t1_col is not None:
        ohlcv[t1_col] = t1_values
    if tp_values is not None and tp_col is not None:
        ohlcv[tp_col] = tp_values
    if sl_values is not None and sl_col is not None:
        ohlcv[sl_col] = sl_values

    return ohlcv


def _decision_to_direction(decision: Any, schema: LabelSchema) -> int:
    """Translate a schema-conforming discrete decision into {-1, 0, +1} direction."""
    if pd.isna(decision):
        return 0
    val = int(decision)
    if schema == LabelSchema.BINARY:
        return 1 if val == 1 else 0
    if schema == LabelSchema.SIGNED_TERNARY:
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0
    if schema == LabelSchema.ORDINAL_TERNARY:
        if val == 2:
            return 1
        if val == 0:
            return -1
        return 0
    raise ValueError(f"Unsupported label_schema: {schema}")


class SignalStrategy(Strategy):
    """
    Causal event-driven strategy adapter consuming projected ML signals.

    Consumes columns emitted by ``PrimarySecondaryClassifier.transform()`` after
    causal projection onto continuous OHLCV bars via ``project_signals_to_bars()``.
    Supports ``BINARY``, ``SIGNED_TERNARY``, and ``ORDINAL_TERNARY`` label schemas,
    optional ``secondary_proba`` gating/sizing, and optional Triple-Barrier TP/SL and
    vertical-barrier (``t1`` / ``max_holding_bars``) exits.

    Attributes
    ----------
    label_schema : LabelSchema or str, default "binary"
        Schema governing neutral and actionable trade directions.
    decision_col : str, default "final_decision"
        Column name holding discrete projected trade decisions.
    proba_col : str, default "secondary_proba"
        Column name holding optional secondary meta-probabilities.
    t1_col : str, default "t1"
        Column name holding optional vertical-barrier exit timestamps.
    long_only : bool, default True
        When ``True``, short signals close open longs without opening shorts.
    min_proba : float, default 0.0
        Minimum ``secondary_proba`` required to open a new position.
    use_proba_sizing : bool, default False
        When ``True``, size orders as a fraction of equity equal to clipped
        ``secondary_proba``.
    tp_pct : float or None, default None
        Optional take-profit fraction relative to fill price.
    sl_pct : float or None, default None
        Optional stop-loss fraction relative to fill price.
    max_holding_bars : int or None, default None
        Optional maximum holding period in bars before forced exit.
    """

    label_schema: LabelSchema | str = LabelSchema.BINARY.value
    decision_col: str = "final_decision"
    proba_col: str = "secondary_proba"
    t1_col: str = "t1"
    long_only: bool = True
    min_proba: float = 0.0
    use_proba_sizing: bool = False
    tp_pct: float | None = None
    sl_pct: float | None = None
    max_holding_bars: int | None = None

    def init(self) -> None:
        """Validate projected signal columns, TP/SL parameters, and cache arrays."""
        for name, val in (("tp_pct", self.tp_pct), ("sl_pct", self.sl_pct)):
            if val is not None:
                if isinstance(val, (bool, np.bool_)):
                    raise ValueError(
                        f"{name} must be a finite positive float, got {val!r}."
                    )
                fval = float(val)
                if not np.isfinite(fval) or fval <= 0.0:
                    raise ValueError(f"{name} must be finite and > 0.0, got {val!r}.")
        if self.sl_pct is not None and float(self.sl_pct) >= 1.0:
            raise ValueError(
                "sl_pct must be < 1.0 so long stop-loss prices stay strictly positive, "
                f"got {self.sl_pct!r}."
            )
        if not self.long_only and self.tp_pct is not None and float(self.tp_pct) >= 1.0:
            raise ValueError(
                "tp_pct must be < 1.0 when long_only=False so short take-profit prices "
                f"stay strictly positive, got {self.tp_pct!r}."
            )

        self._schema = LabelSchema(self.label_schema)
        df = self.data.df
        if self.decision_col not in df.columns:
            raise ValueError(
                f"Decision column '{self.decision_col}' not found in backtest data. "
                "Project signals onto OHLCV bars via project_signals_to_bars() first."
            )
        self._decisions = df[self.decision_col].to_numpy()
        self._probas = (
            df[self.proba_col].to_numpy(dtype=float)
            if self.proba_col and self.proba_col in df.columns
            else None
        )
        self._t1s = (
            normalise_utc_timestamps(df[self.t1_col])
            if self.t1_col and self.t1_col in df.columns
            else None
        )
        self._bar_times = (
            normalise_utc_timestamps(df.index) if self._t1s is not None else None
        )
        self._entry_bar_idx: int | None = None
        self._active_t1: pd.Timestamp | None = None

    def _reset_position_state(self) -> None:
        self._entry_bar_idx = None
        self._active_t1 = None

    def _passes_entry_proba_gate(self, bar_idx: int) -> bool:
        """Return True when secondary_proba permits opening a new position."""
        threshold = float(self.min_proba)
        if threshold <= 0.0 or self._probas is None:
            return True
        proba = float(self._probas[bar_idx])
        return bool(np.isfinite(proba) and proba >= threshold)

    def _is_trade_on_close(self) -> bool:
        return bool(getattr(self._broker, "_trade_on_close", False))

    def _build_order_kwargs(
        self, direction: int, bar_idx: int, close_price: float
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if (
            self.use_proba_sizing
            and self._probas is not None
            and np.isfinite(self._probas[bar_idx])
        ):
            # In backtesting.py, 0 < size < 1 represents fraction of equity
            kwargs["size"] = float(np.clip(self._probas[bar_idx], 0.01, 0.9999))

        # Only pre-attach Close-based TP/SL when filling on signal bar close;
        # next-open orders anchor TP/SL to trade.entry_price once filled.
        if self._is_trade_on_close():
            adjusted_fn = getattr(self._broker, "_adjusted_price", None)
            anchor_price = (
                float(adjusted_fn(direction, close_price))
                if callable(adjusted_fn)
                else close_price
            )
            if direction > 0:
                if self.tp_pct is not None and self.tp_pct > 0:
                    kwargs["tp"] = anchor_price * (1.0 + float(self.tp_pct))
                if self.sl_pct is not None and self.sl_pct > 0:
                    kwargs["sl"] = anchor_price * (1.0 - float(self.sl_pct))
            elif direction < 0:
                if self.tp_pct is not None and self.tp_pct > 0:
                    kwargs["tp"] = anchor_price * (1.0 - float(self.tp_pct))
                if self.sl_pct is not None and self.sl_pct > 0:
                    kwargs["sl"] = anchor_price * (1.0 + float(self.sl_pct))
        return kwargs

    def _anchor_open_trades_tp_sl(self) -> bool:
        """Anchor TP/SL to fill price for next-open executions and close fill-bar breaches.

        Returns ``True`` if any newly filled trade breached its entry-anchored
        SL/TP intrabar on the fill bar and was queued for immediate closure.
        """
        if self._is_trade_on_close():
            return False

        has_tp = self.tp_pct is not None and float(self.tp_pct) > 0.0
        has_sl = self.sl_pct is not None and float(self.sl_pct) > 0.0
        if not (has_tp or has_sl):
            return False

        tp_pct = float(self.tp_pct) if has_tp else 0.0
        sl_pct = float(self.sl_pct) if has_sl else 0.0
        bar_low = float(self.data.Low[-1])
        bar_high = float(self.data.High[-1])
        closed_any = False

        for trade in list(self.trades):
            needs_tp = has_tp and trade.tp is None
            needs_sl = has_sl and trade.sl is None
            if not (needs_tp or needs_sl):
                continue

            entry_price = float(trade.entry_price)
            if trade.is_long:
                tp_price = entry_price * (1.0 + tp_pct) if has_tp else None
                sl_price = entry_price * (1.0 - sl_pct) if has_sl else None
                sl_breached = needs_sl and sl_price is not None and bar_low <= sl_price
                tp_breached = needs_tp and tp_price is not None and bar_high >= tp_price
            else:
                tp_price = entry_price * (1.0 - tp_pct) if has_tp else None
                sl_price = entry_price * (1.0 + sl_pct) if has_sl else None
                sl_breached = needs_sl and sl_price is not None and bar_high >= sl_price
                tp_breached = needs_tp and tp_price is not None and bar_low <= tp_price

            if needs_tp and tp_price is not None:
                trade.tp = tp_price
            if needs_sl and sl_price is not None:
                trade.sl = sl_price

            # Conservative SL-first evaluation for fill-bar intrabar breaches
            if sl_breached or tp_breached:
                trade.close()
                closed_any = True

        return closed_any

    def next(self) -> None:
        """Enforce vertical barriers, anchor TP/SL levels, and act on bar signals."""
        bar_idx = len(self.data) - 1
        current_time = (
            self._bar_times.iloc[bar_idx]
            if self._bar_times is not None
            else self.data.index[-1]
        )

        # Clear stale tracking if broker already closed position via TP/SL
        if not self.position:
            self._reset_position_state()

        # 1. Anchor next-open TP/SL (and guard fill-bar breaches) before vertical barriers
        if self.position:
            if self._anchor_open_trades_tp_sl():
                self._reset_position_state()
                return

            if (
                self._active_t1 is not None
                and pd.notna(self._active_t1)
                and current_time >= self._active_t1
            ):
                self.position.close()
                self._reset_position_state()
                return

            if (
                self.max_holding_bars is not None
                and self._entry_bar_idx is not None
                and (bar_idx - self._entry_bar_idx) >= int(self.max_holding_bars)
            ):
                self.position.close()
                self._reset_position_state()
                return

        # 2. Evaluate causal signal at current bar
        direction = _decision_to_direction(self._decisions[bar_idx], self._schema)
        if direction == 0:
            return

        close_price = float(self.data.Close[-1])

        if direction > 0:
            if self.position.is_short:
                self.position.close()
                self._reset_position_state()
            if not self.position.is_long and self._passes_entry_proba_gate(bar_idx):
                order_kwargs = self._build_order_kwargs(1, bar_idx, close_price)
                self.buy(**order_kwargs)
                self._entry_bar_idx = bar_idx
                self._active_t1 = (
                    self._t1s.iloc[bar_idx] if self._t1s is not None else None
                )
        elif direction < 0:
            if self.position.is_long:
                self.position.close()
                self._reset_position_state()
            if (
                not self.long_only
                and not self.position.is_short
                and self._passes_entry_proba_gate(bar_idx)
            ):
                order_kwargs = self._build_order_kwargs(-1, bar_idx, close_price)
                self.sell(**order_kwargs)
                self._entry_bar_idx = bar_idx
                self._active_t1 = (
                    self._t1s.iloc[bar_idx] if self._t1s is not None else None
                )
