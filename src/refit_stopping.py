"""Training-only plateau monitors and validation-calibrated protocol selection.

These are practical computational stopping rules, not optimality certificates.
The monitor has no validation inputs. Selection is a separate, offline operation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


TWO_STEP_TOLERANCES = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5)
ONE_STEP_TOLERANCES = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5)
CHECK_EVERY = 10
CONSECUTIVE_PASSES = 3
STRICT_VALIDATION_SLACK = 1e-4
PRACTICAL_VALIDATION_SLACK = 1e-3
PREFERRED_STOP_EPOCH = 150  # Calibration priority only; never a monitor threshold.
MAX_REFIT_EPOCHS = 1000
PROTOCOL_VERSION = "gas_nn_training_plateau_v3.1"


def relative_change(current: float, previous: float) -> float:
    """Absolute relative change, including for negative score-matching losses."""
    return abs(current - previous) / max(1.0, abs(previous))


@dataclass(frozen=True)
class TrainingCheckpoint:
    epoch: int
    data_loss: float
    effective_objective: float
    valid: bool
    checksum: str

    @property
    def eligible(self) -> bool:
        return (self.valid and math.isfinite(self.data_loss)
                and math.isfinite(self.effective_objective))


class PlateauMonitor:
    """First plateau and strict-best objective in its observed eligible prefix.

    A valid baseline supplies zero comparisons. Gaps/invalidity reset the
    streak. Once stopped, the returned checkpoint is immutable even if the
    training trajectory continues. Exact objective ties retain the earlier one.
    """

    def __init__(self, epsilon: float, *, check_every: int = CHECK_EVERY,
                 consecutive_passes: int = CONSECUTIVE_PASSES,
                 data_only: bool = False) -> None:
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if check_every < 1 or consecutive_passes < 1:
            raise ValueError("checkpoint interval and streak must be positive")
        self.epsilon = epsilon
        self.check_every = check_every
        self.consecutive_passes = consecutive_passes
        self.data_only = data_only
        self.previous: TrainingCheckpoint | None = None
        self.best: TrainingCheckpoint | None = None
        self.returned: TrainingCheckpoint | None = None
        self.stop_epoch: int | None = None
        self.streak = 0
        self.history: list[dict[str, Any]] = []
        self._recent: list[TrainingCheckpoint] = []

    def observe(self, checkpoint: TrainingCheckpoint) -> dict[str, Any]:
        if checkpoint.epoch < 0 or checkpoint.epoch % self.check_every:
            raise ValueError("checkpoint must be on the scheduled epoch grid")
        if self.previous is not None and checkpoint.epoch <= self.previous.epoch:
            raise ValueError("checkpoints must be strictly chronological")
        previous = self.previous
        adjacent = previous is not None and checkpoint.epoch - previous.epoch == self.check_every
        comparable = bool(adjacent and previous.eligible and checkpoint.eligible)
        d_data = relative_change(checkpoint.data_loss, previous.data_loss) if comparable else None
        d_objective = relative_change(checkpoint.effective_objective, previous.effective_objective) if comparable else None
        data_pass = bool(comparable and d_data < self.epsilon)
        objective_pass = bool(comparable and d_objective < self.epsilon)
        passed = data_pass and (self.data_only or objective_pass)
        self.streak = self.streak + 1 if passed else 0
        if not comparable:
            self._recent = []
        self._recent.append(checkpoint)
        self._recent = self._recent[-(self.consecutive_passes + 1):]
        # Later observations must not change the checkpoint attributed to a stop.
        if self.stop_epoch is None:
            if checkpoint.eligible and (self.best is None or checkpoint.effective_objective < self.best.effective_objective):
                self.best = checkpoint
            if self.streak >= self.consecutive_passes:
                self.stop_epoch = checkpoint.epoch
                self.returned = self.best
        cumulative_ready = len(self._recent) == self.consecutive_passes + 1
        row = {
            "epoch": checkpoint.epoch, "epsilon": self.epsilon,
            "training_rule_valid": checkpoint.eligible,
            "previous_scheduled_checkpoint_valid": bool(comparable),
            "d_data": d_data, "d_objective": d_objective,
            "signed_data_change": checkpoint.data_loss - previous.data_loss if comparable else None,
            "signed_objective_change": checkpoint.effective_objective - previous.effective_objective if comparable else None,
            "data_only_pass": data_pass, "objective_only_pass": objective_pass,
            "combined_pass": passed, "streak": self.streak,
            "cumulative_data_change": checkpoint.data_loss - self._recent[0].data_loss if cumulative_ready else None,
            "cumulative_objective_change": checkpoint.effective_objective - self._recent[0].effective_objective if cumulative_ready else None,
            "first_stop": checkpoint.epoch == self.stop_epoch,
        }
        self.history.append(row)
        self.previous = checkpoint
        return row

    def result(self) -> dict[str, Any]:
        returned = self.returned
        maximum = self.previous.epoch if self.previous is not None else 0
        stop_row = next((r for r in self.history if r["first_stop"]), {})
        return {
            "epsilon": self.epsilon, "check_every": self.check_every,
            "streak_requirement": self.consecutive_passes,
            "maximum_observed_epoch": maximum, "stop_epoch": self.stop_epoch,
            "returned_epoch": returned.epoch if returned else None,
            "returned_checksum": returned.checksum if returned else None,
            "returned_training_data_loss": returned.data_loss if returned else None,
            "returned_effective_objective": returned.effective_objective if returned else None,
            "status": "practical_plateau" if returned else "not_reached_within_observed_history",
            "convergence_reached": returned is not None,
            "observed_updates_after_stop": maximum - self.stop_epoch if returned else None,
            **{k: stop_row.get(k) for k in ("d_data", "d_objective", "streak", "cumulative_data_change", "cumulative_objective_change")},
        }


def replay(checkpoints: Iterable[TrainingCheckpoint], epsilon: float, *,
           data_only: bool = False) -> PlateauMonitor:
    monitor = PlateauMonitor(epsilon, data_only=data_only)
    for checkpoint in checkpoints:
        monitor.observe(checkpoint)
    return monitor


def select_rule(rows: Iterable[Mapping[str, Any]], reference: float) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Apply the declared four-tier quality/speed ordering deterministically."""
    if not math.isfinite(reference):
        raise ValueError("validation reference must be finite")
    enriched = []
    for order, original in enumerate(rows):
        row = dict(original)
        value = row.get("returned_validation_nll")
        valid = (row.get("stop_epoch") is not None and bool(row.get("numerically_valid", False))
                 and value is not None and math.isfinite(value))
        gap = float(value) - reference if value is not None and math.isfinite(value) else None
        strict = bool(valid and gap <= STRICT_VALIDATION_SLACK)
        practical = bool(valid and gap <= PRACTICAL_VALIDATION_SLACK)
        fast = bool(valid and row["stop_epoch"] <= PREFERRED_STOP_EPOCH)
        tier = 1 if strict and fast else 2 if practical and fast else 3 if strict else 4 if practical else None
        deployable = bool(row.get("deployment_eligible", True))
        row.update(reference=reference, validation_gap=gap, strict_eligible=strict,
                   practical_eligible=practical, speed_target_met=fast,
                   quality_tier=tier, candidate_order=order, selected=False,
                   selection_reason=("not_reached_within_observed_history" if row.get("stop_epoch") is None
                                     else "nondeployable_fitted_GAS_NLL_diagnostic" if not deployable
                                     else "invalid_returned_checkpoint" if not valid
                                     else "outside_practical_validation_allowance" if tier is None
                                     else "eligible_not_selected"))
        enriched.append(row)
    eligible = [r for r in enriched if r["quality_tier"] is not None and r.get("deployment_eligible", True)]
    if not eligible:
        return None, enriched
    chosen = min(eligible, key=lambda r: (r["quality_tier"], r["stop_epoch"],
                 r["returned_validation_nll"], r["epsilon"], r["candidate_order"]))
    chosen["selected"] = True
    chosen["selection_reason"] = f"tier_{chosen['quality_tier']}: earliest work epoch, lower validation NLL, smaller epsilon, candidate order"
    return dict(chosen), enriched


def json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def atomic_json(path: Path, payload: Any, *, immutable: bool = False) -> str:
    """Atomic JSON publication; immutable mode refuses even an identical overwrite."""
    content = json_bytes(payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if immutable:
            os.link(name, path)  # atomic create-if-absent; cannot replace a successful protocol
        else:
            os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return hashlib.sha256(content).hexdigest()


def freeze_protocol(path: Path, payload: Mapping[str, Any]) -> str:
    if payload.get("status") != "validated" or payload.get("one_step_policy", {}).get("epsilon") is None:
        raise ValueError("cannot freeze an unsupported one-step refit protocol")
    digest = atomic_json(path, dict(payload), immutable=True)
    atomic_json(Path(path).with_suffix(".sha256.json"), {"sha256": digest}, immutable=True)
    return digest


def load_protocol(path: Path, expected_hash: str) -> dict[str, Any]:
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_hash:
        raise ValueError("frozen refit protocol SHA-256 mismatch")
    protocol = json.loads(content)
    if protocol.get("status") != "validated" or protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("unsupported or unvalidated refit protocol")
    return protocol
