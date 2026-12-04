"""Neural estimation of a standardized innovation's density score.

The network estimates

    psi(z) = -d log p(z) / dz.

If the network-implied density is already identified to mean zero and unit
variance, the corresponding log-variance GAS score is

    s_t = 0.5 * (psi(z_t) * z_t - 1).

No density observations are needed for training.  The one-dimensional score
matching objective identifies ``psi`` from samples of ``z`` using integration
by parts.  :class:`src.gas.NeuralInnovation` subsequently relocates and
rescales the reconstructed density and applies the associated score change of
variables before it is used in GAS.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ScoreNetworkConfig:
    """Architecture settings stored alongside a trained network."""

    hidden_size: int = 32
    hidden_layers: int = 2
    odd_symmetry: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if self.hidden_layers < 1:
            raise ValueError("hidden_layers must be positive")


@dataclass(frozen=True)
class BoundaryDiagnostics:
    """Boundary-sign diagnostics for a negative density-score network.

    At the finite reconstruction bounds ``[-boundary, boundary]``, an
    integrable constant-score tail requires ``psi(-boundary) < 0`` and
    ``psi(boundary) > 0``.  ``threshold`` is a positive numerical margin that
    keeps the learned scores away from the non-integrable zero boundary.
    """

    boundary: float
    threshold: float
    psi_left: float
    psi_right: float
    penalty_left: float
    penalty_right: float
    boundary_left_valid: bool
    boundary_right_valid: bool

    @property
    def penalty_total_unweighted(self) -> float:
        return self.penalty_left + self.penalty_right

    @property
    def boundary_valid(self) -> bool:
        return self.boundary_left_valid and self.boundary_right_valid


class NegativeLogDensityDerivativeNN(nn.Module):
    """Smooth MLP approximation to ``-d log p(z) / dz``.

    ``tanh`` activations are used because score matching differentiates the
    output with respect to the input.  If ``odd_symmetry`` is enabled, the
    returned function is ``(raw(z) - raw(-z)) / 2``.  This option is useful
    when a symmetric innovation distribution is an intentional assumption.
    """

    def __init__(self, config: ScoreNetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config or ScoreNetworkConfig()

        layers: list[nn.Module] = []
        input_size = 1
        for _ in range(self.config.hidden_layers):
            layers.extend(
                [nn.Linear(input_size, self.config.hidden_size), nn.Tanh()]
            )
            input_size = self.config.hidden_size
        layers.append(nn.Linear(input_size, 1))
        self.network = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use stable initial weights and a zero initial output offset."""

        linear_layers = [
            module for module in self.network if isinstance(module, nn.Linear)
        ]
        for layer in linear_layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(linear_layers[-1].weight)

    def _raw_forward(self, z_column: Tensor) -> Tensor:
        return self.network(z_column)

    def forward(self, z: Tensor) -> Tensor:
        """Evaluate the estimated negative log-density derivative.

        Scalars, vectors, and tensors whose final dimension is one are
        accepted.  The output has the same shape as the input.
        """

        original_shape = z.shape
        if z.ndim == 0:
            z_column = z.reshape(1, 1)
        elif z.ndim == 1:
            z_column = z.unsqueeze(-1)
        elif z.shape[-1] == 1:
            z_column = z.reshape(-1, 1)
        else:
            raise ValueError("z must be scalar, one-dimensional, or end in size 1")

        raw_score = self._raw_forward(z_column)
        if self.config.odd_symmetry:
            raw_score = 0.5 * (raw_score - self._raw_forward(-z_column))
        return raw_score.reshape(original_shape)


def _model_tensor(model: nn.Module, z: Tensor | float | list[float]) -> Tensor:
    """Convert an input to the model's device and floating-point dtype."""

    try:
        parameter = next(model.parameters())
    except StopIteration as error:
        raise ValueError("model must have at least one parameter") from error
    return torch.as_tensor(z, dtype=parameter.dtype, device=parameter.device)


def negative_log_density_derivative(
    model: nn.Module, z: Tensor | float | list[float]
) -> Tensor:
    """Return the neural approximation ``psi(z) = -d log p(z) / dz``."""

    return model(_model_tensor(model, z))


def score_term(
    model: nn.Module, z: Tensor | float | list[float]
) -> Tensor:
    """Compute the raw-network log-variance score diagnostic.

    Parameters
    ----------
    model:
        A trained model returning ``-d log p(z) / dz``.
    z:
        Standardized innovations.  This function deliberately does not
        standardize raw returns; in a GAS recursion, ``z_t`` depends on the
        current conditional location and variance.

    Returns
    -------
    Tensor
        ``0.5 * (model(z) * z - 1)`` with the same shape as ``z``.

    Notes
    -----
    This helper does not perform innovation-density relocation or rescaling.
    The neural :class:`src.gas.GasModel` uses the identified score supplied by
    :class:`src.gas.NeuralInnovation` instead.
    """

    z_tensor = _model_tensor(model, z)
    psi = model(z_tensor)
    return 0.5 * (psi * z_tensor - 1.0)


def score_matching_loss(model: nn.Module, z: Tensor) -> Tensor:
    """Hyvarinen loss for a negative density-score network.

    For ``psi(z) = -d log p(z)/dz``, integration by parts gives the population
    objective

        E[0.5 * psi(z)^2 - d psi(z)/dz].

    Its minimizer is the requested negative log-density derivative.  The input
    is cloned so callers do not have to manage ``requires_grad`` themselves.
    """

    if not torch.is_floating_point(z):
        raise TypeError("z must be a floating-point tensor")
    z_with_grad = z.detach().clone().requires_grad_(True)
    psi = model(z_with_grad)
    derivative = torch.autograd.grad(
        outputs=psi.sum(),
        inputs=z_with_grad,
        create_graph=True,
    )[0]
    return (0.5 * psi.square() - derivative).mean()


def boundary_penalties(
    model: nn.Module,
    *,
    boundary: float,
    threshold: float,
) -> tuple[Tensor, Tensor]:
    """Return differentiable left and right boundary-sign penalties.

    The repository defines ``psi(z) = -d log p(z) / dz``.  Consequently the
    desired margin conditions are ``psi(-B) <= -tau`` and
    ``psi(B) >= tau``.  The returned penalties are

    ``relu(tau + psi(-B))**2`` and ``relu(tau - psi(B))**2``.
    """

    if not math.isfinite(boundary) or boundary <= 0:
        raise ValueError("boundary must be positive and finite")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be positive and finite")

    boundary_tensor = _model_tensor(model, [-boundary, boundary])
    boundary_scores = model(boundary_tensor)
    penalty_left = torch.relu(threshold + boundary_scores[0]).square()
    penalty_right = torch.relu(threshold - boundary_scores[1]).square()
    return penalty_left, penalty_right


def boundary_penalized_score_matching_loss(
    model: nn.Module,
    z: Tensor,
    *,
    boundary: float,
    threshold: float,
    penalty_weight: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return total loss and its score-matching and boundary components."""

    if not math.isfinite(penalty_weight) or penalty_weight <= 0:
        raise ValueError("penalty_weight must be positive and finite")
    matching_loss = score_matching_loss(model, z)
    penalty_left, penalty_right = boundary_penalties(
        model,
        boundary=boundary,
        threshold=threshold,
    )
    total_loss = matching_loss + penalty_weight * (
        penalty_left + penalty_right
    )
    return total_loss, matching_loss, penalty_left, penalty_right


def evaluate_boundary_diagnostics(
    model: nn.Module,
    *,
    boundary: float,
    threshold: float,
) -> BoundaryDiagnostics:
    """Evaluate boundary scores, penalties, and margin validity."""

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            penalty_left, penalty_right = boundary_penalties(
                model,
                boundary=boundary,
                threshold=threshold,
            )
            boundary_scores = model(
                _model_tensor(model, [-boundary, boundary])
            )
        psi_left, psi_right = (
            float(value) for value in boundary_scores.detach().cpu().tolist()
        )
    finally:
        model.train(was_training)

    return BoundaryDiagnostics(
        boundary=float(boundary),
        threshold=float(threshold),
        psi_left=psi_left,
        psi_right=psi_right,
        penalty_left=float(penalty_left.detach().cpu()),
        penalty_right=float(penalty_right.detach().cpu()),
        boundary_left_valid=psi_left <= -threshold,
        boundary_right_valid=psi_right >= threshold,
    )


def save_score_model(
    model: NegativeLogDensityDerivativeNN,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Save architecture, weights, and data/training metadata."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "metadata": dict(metadata or {}),
    }
    torch.save(checkpoint, output_path)


def load_score_model(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[NegativeLogDensityDerivativeNN, dict[str, Any]]:
    """Load a score network and its metadata for use in a GAS model."""

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch versions before the weights_only argument.
        checkpoint = torch.load(path, map_location=device)

    if checkpoint.get("format_version") != 1:
        raise ValueError("unsupported score-model checkpoint format")

    config = ScoreNetworkConfig(**checkpoint["model_config"])
    model = NegativeLogDensityDerivativeNN(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, dict(checkpoint.get("metadata", {}))
