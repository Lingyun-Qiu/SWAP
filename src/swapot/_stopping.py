from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Literal, Optional, Protocol, Tuple

import numpy as np


StoppingRuleName = Literal[
    "legacy_zero_swap",
    "fixed",
    "stationarity",
]
DEFAULT_STOPPING_RULE: StoppingRuleName = "legacy_zero_swap"
STOPPING_RULES = (
    "legacy_zero_swap",
    "fixed",
    "stationarity",
)
DEFAULT_STATIONARITY_THRESHOLD = 0.02
DEFAULT_STATIONARITY_WARMUP_EPOCH = 50
DEFAULT_STATIONARITY_EMA_DECAY = 0.9
DEFAULT_STATIONARITY_PATIENCE = 1
_EPS = 1e-15
_COMPUTE_DTYPES = ("float64", "float32")


def _scalar_type(compute_dtype: str) -> type[np.floating]:
    if compute_dtype not in _COMPUTE_DTYPES:
        raise ValueError("compute_dtype must be 'float64' or 'float32'.")
    return np.dtype(compute_dtype).type


@dataclass(frozen=True)
class StoppingState:
    epoch: int
    max_epochs: int
    num_points: int
    current_cost: float
    zero_swap_streak: int
    swaps_this_epoch: int
    accepted_delta_sum: float


@dataclass(frozen=True)
class StoppingDecision:
    stop: bool
    reason: str = ""
    diagnostics: Dict[str, object] = field(default_factory=dict)


class StoppingRule(Protocol):
    name: str

    def update(self, state: StoppingState) -> StoppingDecision:
        ...

    def final_reason(self, epochs_run: int, max_epochs: int) -> str:
        ...


def _target_diagnostics(
    *,
    current_cost: float,
    target_cost: Optional[float],
) -> Dict[str, object]:
    return _target_diagnostics_for_dtype(
        current_cost=current_cost,
        target_cost=target_cost,
        compute_dtype="float64",
    )


def _target_diagnostics_for_dtype(
    *,
    current_cost: float,
    target_cost: Optional[float],
    compute_dtype: str,
) -> Dict[str, object]:
    scalar_type = _scalar_type(compute_dtype)
    current_value = scalar_type(current_cost)
    target_value = None if target_cost is None else scalar_type(target_cost)
    target_reached = (
        bool(current_value <= target_value)
        if target_value is not None
        else False
    )
    return {
        "target_cost": None if target_value is None else float(target_value),
        "target_gap": None
        if target_value is None
        else float(scalar_type(current_value - target_value)),
        "target_reached": target_reached,
    }


@dataclass
class FixedEpochStoppingRule:
    target_cost: Optional[float] = None
    name: str = "fixed"

    def update(self, state: StoppingState) -> StoppingDecision:
        compute_dtype = getattr(self, "_compute_dtype", "float64")
        scalar_type = _scalar_type(compute_dtype)
        diagnostics = {
            "stopping_rule": self.name,
            "epoch": int(state.epoch),
            "max_epochs": int(state.max_epochs),
            "zero_swap_streak": int(state.zero_swap_streak),
        }
        diagnostics.update(
            _target_diagnostics_for_dtype(
                current_cost=scalar_type(state.current_cost),
                target_cost=self.target_cost,
                compute_dtype=compute_dtype,
            )
        )
        if diagnostics["target_reached"]:
            return StoppingDecision(
                stop=True,
                reason="target_cost",
                diagnostics=diagnostics,
            )
        return StoppingDecision(stop=False, diagnostics=diagnostics)

    def final_reason(self, epochs_run: int, max_epochs: int) -> str:
        return "max_epochs" if epochs_run >= max_epochs else "completed"


@dataclass
class LegacyZeroSwapStoppingRule(FixedEpochStoppingRule):
    patience: int = 25
    min_epochs: int = 10
    name: str = "legacy_zero_swap"

    def update(self, state: StoppingState) -> StoppingDecision:
        decision = super().update(state)
        diagnostics = dict(decision.diagnostics)
        diagnostics["legacy_patience"] = int(self.patience)
        diagnostics["legacy_min_epochs"] = int(self.min_epochs)
        if decision.stop:
            return StoppingDecision(
                stop=True,
                reason=decision.reason,
                diagnostics=diagnostics,
            )
        if state.epoch >= self.min_epochs and state.zero_swap_streak >= self.patience:
            return StoppingDecision(
                stop=True,
                reason="legacy_zero_swap_patience",
                diagnostics=diagnostics,
            )
        return StoppingDecision(stop=False, diagnostics=diagnostics)


@dataclass
class StationarityStoppingRule(FixedEpochStoppingRule):
    threshold: float = DEFAULT_STATIONARITY_THRESHOLD
    warmup_epoch: int = DEFAULT_STATIONARITY_WARMUP_EPOCH
    ema_decay: float = DEFAULT_STATIONARITY_EMA_DECAY
    patience: int = DEFAULT_STATIONARITY_PATIENCE
    name: str = "stationarity"
    rho_bar: float = 0.0
    d_bar: float = 0.0
    rho_bar_warmup: Optional[float] = None
    d_bar_warmup: Optional[float] = None
    stationarity_streak: int = 0

    def update(self, state: StoppingState) -> StoppingDecision:
        compute_dtype = getattr(self, "_compute_dtype", "float64")
        scalar_type = _scalar_type(compute_dtype)
        decision = super().update(state)
        diagnostics = dict(decision.diagnostics)

        rho = scalar_type(
            scalar_type(state.swaps_this_epoch)
            / scalar_type(max(int(state.num_points), 1))
        )
        d_value = scalar_type(
            np.abs(scalar_type(state.accepted_delta_sum))
            / np.maximum(
                np.abs(scalar_type(state.current_cost)),
                scalar_type(_EPS),
            )
        )
        decay = scalar_type(self.ema_decay)
        one_minus_decay = scalar_type(scalar_type(1.0) - decay)
        self.rho_bar = float(
            scalar_type(
                decay * scalar_type(self.rho_bar) + one_minus_decay * rho
            )
        )
        self.d_bar = float(
            scalar_type(
                decay * scalar_type(self.d_bar) + one_minus_decay * d_value
            )
        )

        if state.epoch == self.warmup_epoch:
            self.rho_bar_warmup = float(
                scalar_type(
                    np.maximum(
                        scalar_type(self.rho_bar),
                        scalar_type(_EPS),
                    )
                )
            )
            self.d_bar_warmup = float(
                scalar_type(
                    np.maximum(
                        scalar_type(self.d_bar),
                        scalar_type(_EPS),
                    )
                )
            )

        warmup_ready = (
            state.epoch >= self.warmup_epoch
            and self.rho_bar_warmup is not None
            and self.d_bar_warmup is not None
        )
        if warmup_ready:
            stationarity_score: Optional[np.floating] = scalar_type(
                scalar_type(0.5)
                * (
                    scalar_type(self.rho_bar)
                    / np.maximum(
                        scalar_type(self.rho_bar_warmup),
                        scalar_type(_EPS),
                    )
                    + scalar_type(self.d_bar)
                    / np.maximum(
                        scalar_type(self.d_bar_warmup),
                        scalar_type(_EPS),
                    )
                )
            )
        else:
            stationarity_score = None

        stationarity_hit = (
            warmup_ready
            and stationarity_score is not None
            and stationarity_score <= scalar_type(self.threshold)
        )
        if stationarity_hit:
            self.stationarity_streak += 1
        else:
            self.stationarity_streak = 0

        diagnostics.update(
            {
                "rho_t": float(rho),
                "d_t": float(d_value),
                "rho_bar_t": float(self.rho_bar),
                "d_bar_t": float(self.d_bar),
                "rho_bar_warmup": self.rho_bar_warmup,
                "d_bar_warmup": self.d_bar_warmup,
                "stationarity_score": (
                    None
                    if stationarity_score is None
                    else float(stationarity_score)
                ),
                "stationarity_threshold": float(self.threshold),
                "stationarity_warmup_epoch": int(self.warmup_epoch),
                "stationarity_ema_decay": float(self.ema_decay),
                "stationarity_patience": int(self.patience),
                "stationarity_hit": bool(stationarity_hit),
                "stationarity_streak": int(self.stationarity_streak),
                "accepted_delta_sum": float(
                    scalar_type(state.accepted_delta_sum)
                ),
            }
        )
        if decision.stop:
            diagnostics["stopping_reason"] = decision.reason
            return StoppingDecision(
                stop=True,
                reason=decision.reason,
                diagnostics=diagnostics,
            )
        diagnostics["stopping_reason"] = ""
        if self.stationarity_streak >= self.patience:
            diagnostics["stopping_reason"] = "stationarity"
            return StoppingDecision(
                stop=True,
                reason="stationarity",
                diagnostics=diagnostics,
            )
        return StoppingDecision(stop=False, diagnostics=diagnostics)


def validate_stopping_rule_name(name: str) -> StoppingRuleName:
    if name not in STOPPING_RULES:
        raise ValueError(
            "stopping_rule must be one of "
            f"{', '.join(STOPPING_RULES)}."
        )
    return name  # type: ignore[return-value]


def resolve_stationarity_parameters(
    *,
    stationarity_threshold: Optional[float],
    stationarity_warmup_epoch: Optional[int],
    stationarity_ema_decay: Optional[float],
    stationarity_patience: Optional[int],
) -> Tuple[float, int, float, int]:
    threshold = (
        DEFAULT_STATIONARITY_THRESHOLD
        if stationarity_threshold is None
        else float(stationarity_threshold)
    )
    warmup_epoch = (
        DEFAULT_STATIONARITY_WARMUP_EPOCH
        if stationarity_warmup_epoch is None
        else int(stationarity_warmup_epoch)
    )
    ema_decay = (
        DEFAULT_STATIONARITY_EMA_DECAY
        if stationarity_ema_decay is None
        else float(stationarity_ema_decay)
    )
    patience = (
        DEFAULT_STATIONARITY_PATIENCE
        if stationarity_patience is None
        else int(stationarity_patience)
    )

    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError("stationarity_threshold must be finite and nonnegative.")
    if warmup_epoch < 1:
        raise ValueError("stationarity_warmup_epoch must be positive.")
    if not math.isfinite(ema_decay) or not (0.0 <= ema_decay < 1.0):
        raise ValueError("stationarity_ema_decay must lie in [0, 1).")
    if patience <= 0:
        raise ValueError("stationarity_patience must be positive.")
    return threshold, warmup_epoch, ema_decay, patience


def _build_stopping_rule(
    *,
    stopping_rule: str,
    target_cost: Optional[float],
    legacy_patience: int,
    legacy_min_epochs: int,
    stationarity_threshold: Optional[float] = None,
    stationarity_warmup_epoch: Optional[int] = None,
    stationarity_ema_decay: Optional[float] = None,
    stationarity_patience: Optional[int] = None,
    compute_dtype: str = "float64",
) -> StoppingRule:
    scalar_type = _scalar_type(compute_dtype)
    cleaned_rule = validate_stopping_rule_name(stopping_rule)
    if target_cost is not None:
        target_value = float(target_cost)
        if not math.isfinite(target_value):
            raise ValueError("target_cost must be finite when provided.")
    else:
        target_value = None
    with np.errstate(over="ignore", invalid="ignore"):
        target_scalar = (
            None if target_value is None else scalar_type(target_value)
        )
    if target_scalar is not None and not np.isfinite(target_scalar):
        raise ValueError(
            "target_cost must remain finite after conversion to compute_dtype."
        )

    if cleaned_rule == "fixed":
        rule: StoppingRule = FixedEpochStoppingRule(
            target_cost=(
                None if target_scalar is None else float(target_scalar)
            ),
        )
        if compute_dtype != "float64":
            setattr(rule, "_compute_dtype", compute_dtype)
        return rule

    if cleaned_rule == "legacy_zero_swap":
        if legacy_patience <= 0:
            raise ValueError("patience must be positive.")
        if legacy_min_epochs < 0:
            raise ValueError("min_epochs must be nonnegative.")
        rule = LegacyZeroSwapStoppingRule(
            target_cost=(
                None if target_scalar is None else float(target_scalar)
            ),
            patience=int(legacy_patience),
            min_epochs=int(legacy_min_epochs),
        )
        if compute_dtype != "float64":
            setattr(rule, "_compute_dtype", compute_dtype)
        return rule

    if cleaned_rule == "stationarity":
        (
            threshold,
            warmup_epoch,
            ema_decay,
            stationarity_patience_value,
        ) = resolve_stationarity_parameters(
            stationarity_threshold=stationarity_threshold,
            stationarity_warmup_epoch=stationarity_warmup_epoch,
            stationarity_ema_decay=stationarity_ema_decay,
            stationarity_patience=stationarity_patience,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            threshold_scalar = scalar_type(threshold)
            ema_decay_scalar = scalar_type(ema_decay)
        if (
            not np.isfinite(threshold_scalar)
            or threshold_scalar < scalar_type(0.0)
            or not np.isfinite(ema_decay_scalar)
            or not (
                scalar_type(0.0)
                <= ema_decay_scalar
                < scalar_type(1.0)
            )
        ):
            raise ValueError(
                "Stationarity parameters must remain finite and within their "
                "valid ranges after conversion to compute_dtype."
            )
        rule = StationarityStoppingRule(
            target_cost=(
                None if target_scalar is None else float(target_scalar)
            ),
            threshold=float(threshold_scalar),
            warmup_epoch=warmup_epoch,
            ema_decay=float(ema_decay_scalar),
            patience=stationarity_patience_value,
            rho_bar=0.0,
            d_bar=0.0,
        )
        if compute_dtype != "float64":
            setattr(rule, "_compute_dtype", compute_dtype)
        return rule

    raise AssertionError(f"Unhandled stopping rule: {cleaned_rule!r}")


def build_stopping_rule(
    *,
    stopping_rule: str,
    target_cost: Optional[float],
    legacy_patience: int,
    legacy_min_epochs: int,
    stationarity_threshold: Optional[float] = None,
    stationarity_warmup_epoch: Optional[int] = None,
    stationarity_ema_decay: Optional[float] = None,
    stationarity_patience: Optional[int] = None,
) -> StoppingRule:
    return _build_stopping_rule(
        stopping_rule=stopping_rule,
        target_cost=target_cost,
        legacy_patience=legacy_patience,
        legacy_min_epochs=legacy_min_epochs,
        stationarity_threshold=stationarity_threshold,
        stationarity_warmup_epoch=stationarity_warmup_epoch,
        stationarity_ema_decay=stationarity_ema_decay,
        stationarity_patience=stationarity_patience,
        compute_dtype="float64",
    )
