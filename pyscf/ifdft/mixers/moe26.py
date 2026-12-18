"""MoE26 from model3/nn_12.best_validation (SimpleScaledMoEPostNN).

The archive preserves the checkpoint's state_dict keys and fitted buffers.
PyXCOpt stores the 79 ML26 integrals per electron, including HF exchange.
"""

from functools import lru_cache
from importlib import resources

import numpy as np
from scipy.special import softmax

from .base import IFMixerBase, MixerResult
from .ml26 import ML26Mixer


@lru_cache(1)
def _default_params():
    data = resources.files("pyscf.ifdft").joinpath("data/moe26_param.npz")
    with resources.as_file(data) as path, np.load(path, allow_pickle=False) as archive:
        return dict(archive)


class MoE26Mixer(IFMixerBase):
    """Combine six scalar experts with a softmax router at temperature 1."""

    nfeatures = 79

    def __init__(self, params):
        params = dict(params)

        def tensor(key, shape, dtype=np.float64):
            array = params.pop(key, None)
            if (
                array is None or array.shape != shape or array.dtype != dtype
                or not np.isfinite(array).all()
            ):
                raise ValueError(
                    f"MoE26 {key} must be finite {np.dtype(dtype)} with shape {shape}"
                )
            return array

        if not tensor("normalization_fitted", (), np.bool_):
            raise ValueError("MoE26 requires fitted router statistics")
        if tensor("temperature", ()) != 1.0:
            raise ValueError("MoE26 requires temperature 1.0")
        self._mean = tensor("training_mean", (79,))
        self._std = tensor("training_std", (79,))
        if np.any(self._std <= 0):
            raise ValueError("MoE26 router standard deviations must be positive")

        def network_outputs(prefix, width, outputs):
            w = tensor(prefix + "0.weight", (width, 79))
            b = tensor(prefix + "0.bias", (width,))
            v = tensor(prefix + "2.weight", (outputs, width))
            c = tensor(prefix + "2.bias", (outputs,))
            # Each router logit is a scalar GELU network sharing the input layer.
            return tuple(
                ML26Mixer({
                    "input_weight": w,
                    "input_bias": b,
                    "output_weight": v[i : i + 1],
                    "output_bias": c[i : i + 1],
                })
                for i in range(outputs)
            )

        self._experts = tuple(
            network_outputs(f"experts.{i}.nn.", 5000, 1)[0] for i in range(6)
        )
        self._router = network_outputs("router.", 32, 6)
        if params:
            raise ValueError(f"Unexpected MoE26 parameters: {sorted(params)}")

    @classmethod
    def from_npz(cls, path=None):
        if path is None:
            return cls(_default_params())
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive)

    def evaluate(
        self, features, *, order: int, need_energy: bool, out=None, context=None
    ) -> MixerResult:
        if order not in (0, 1, 2):
            raise ValueError(f"Unsupported derivative order {order}")
        features = np.asarray(features, dtype=np.float64)
        if features.shape not in ((self.nfeatures,), (1, self.nfeatures)):
            raise ValueError(f"MoE26 expects one 79-feature vector, got {features.shape}")
        scale = ML26Mixer._feature_scale(context)
        x = features.reshape(-1) / scale
        z = (x - self._mean) / self._std
        # With no context the scalar networks operate at unit scale. Their
        # values are needed even for derivative-only calls because gates vary.
        logits = [net.evaluate(z, order=order, need_energy=True) for net in self._router]
        experts = [net.evaluate(x, order=order, need_energy=True) for net in self._experts]
        gates = softmax([r.energy for r in logits])
        values = np.array([r.energy for r in experts])
        mixture = gates @ values

        result = out if out is not None else MixerResult()
        result.energy = float(scale * mixture) if need_energy else None
        result.gradient = result.hessian = None
        if order >= 1:
            # d log(g_k)/dx is the centered logit gradient.
            gradients = np.stack([r.gradient for r in experts])
            scores = np.stack([r.gradient for r in logits]) / self._std
            scores -= gates @ scores
            residual = gates * (values - mixture)
            result.gradient = gates @ gradients + residual @ scores
        if order == 2:
            # Differentiate both the expert outputs and the softmax gates.
            # E = N * mixture(I/N), so the integral Hessian scales as 1/N.
            hessian = sum(g * r.hessian for g, r in zip(gates, experts))
            router_hess = sum(w * r.hessian for w, r in zip(residual, logits))
            hessian += router_hess / np.outer(self._std, self._std)
            hessian += scores.T @ (residual[:, None] * scores)
            cross = gradients.T @ (gates[:, None] * scores)
            result.hessian = (hessian + cross + cross.T) / scale
        return result


__all__ = ["MoE26Mixer"]
