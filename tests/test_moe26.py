from importlib import resources

import numpy as np
import pytest
from pyscf import dft, gto, ifdft

from pyscf.ifdft.mixers import MixerResult, MoE26Mixer
from pyscf.ifdft.models import IFContext
from pyscf.ifdft.registry import get_functional


def test_moe26_registration_and_checkpoint():
    model = get_functional("MoE26")
    assert get_functional("mgga_xc_moe26") is get_functional("MOE26") is model
    assert model.nfeatures == model.mixer.nfeatures == 79
    assert model.feature_labels == get_functional("ML26").feature_labels
    assert model.feature_labels[-1] == "e_hf_exchange"
    assert model.hf_coeff == 0.0

    # Float64 SimpleScaledMoEPostNN, model3/nn_12.best_validation.
    # These two inputs exercise distributed and nearly single-expert routing.
    j = np.arange(1, 79, dtype=float)
    features = np.r_[10 * (-0.25 / j + 0.01 * np.sin(j)), -4.5]
    ctx = IFContext(None, False, 10)
    assert model.eval_energy(features, ctx) == pytest.approx(-1.432167214227651, abs=1e-10)

    resource = resources.files("pyscf.ifdft").joinpath("data/moe26_param.npz")
    with resources.as_file(resource) as path:
        mixer = MoE26Mixer.from_npz(path)
    features = np.r_[17 * (-0.2 / np.sqrt(j) + 0.02 * np.cos(0.5 * j)), -8.25]
    energy = mixer.energy(features, IFContext(None, True, (9, 8)))
    assert energy == pytest.approx(-13.517672886406821, abs=1e-10)


def test_moe26_derivatives_include_routing():
    mixer = get_functional("MoE26").mixer
    j = np.arange(1, 79, dtype=float)
    features = np.r_[10 * (-0.25 / j + 0.01 * np.sin(j)), -4.5]
    ctx = IFContext(None, False, 10)
    out = MixerResult(energy=1.0)
    result = mixer.evaluate(
        features[None], order=2, need_energy=False, out=out, context=ctx
    )
    assert result is out and out.energy is None
    grad, hess = result.gradient, result.hessian
    # PyTorch autograd with respect to extensive integrals at fixed N.
    np.testing.assert_allclose(
        grad[[0, 65, 78]], [0.03862687259188654, 7.487767276210069, 0.7900869307756541],
        rtol=0, atol=1e-10,
    )
    np.testing.assert_allclose(
        hess[78, [0, 65, 78]],
        [-0.0018011483535721874, 2.9788458000085174, 0.0052064956774977265],
        rtol=0, atol=1e-10,
    )
    np.testing.assert_allclose(hess, hess.T, rtol=0, atol=1e-10)
    for idx in (0, 65, 78):
        step = 1e-6
        delta = np.zeros(79)
        delta[idx] = step
        ep, gp = mixer.energy_gradient(features + delta, ctx)
        em, gm = mixer.energy_gradient(features - delta, ctx)
        np.testing.assert_allclose(grad[idx], (ep - em) / (2 * step), atol=1e-7)
        np.testing.assert_allclose(hess[:, idx], (gp - gm) / (2 * step), atol=1e-6)


def test_moe26_rejects_invalid_inputs_and_router_state():
    mixer = get_functional("MoE26").mixer
    with pytest.raises(ValueError, match="79-feature"):
        mixer.energy(np.zeros(78))
    with pytest.raises(ValueError, match="electron count"):
        mixer.energy(np.zeros(79), IFContext(None, False, 0))

    resource = resources.files("pyscf.ifdft").joinpath("data/moe26_param.npz")
    with resources.as_file(resource) as path, np.load(path, allow_pickle=False) as archive:
        params = dict(archive)
    for key, value in (
        ("normalization_fitted", np.array(False)),
        ("temperature", np.array(0.5)),
        ("training_std", np.zeros(79)),
        ("router.0.weight", np.zeros((32, 78))),
        ("experts.5.nn.2.bias", np.array([np.nan])),
    ):
        with pytest.raises(ValueError):
            MoE26Mixer({**params, key: value})


@pytest.mark.parametrize(
    "post, density, atom, spin",
    [
        (ifdft.IFPostRKS, dft.RKS, "H 0 0 0; H 0 0 0.74", 0),
        (ifdft.IFPostUKS, dft.UKS, "Li 0 0 0", 1),
    ],
)
def test_moe26_on_mn15_density(post, density, atom, spin):
    mol = gto.M(atom=atom, spin=spin, basis="sto-3g", verbose=0)
    mf = density(mol, xc="MN15")
    mf.grids.level = 0
    mf.grids.prune = None
    mf.kernel()
    assert mf.converged
    grids = dict(grids=mf.grids, nlcgrids=mf.grids)
    result = post(mf, xc="MoE26", **grids).kernel()
    ref = post(mf, xc="ML26", **grids).kernel()
    assert result.density_mf is mf
    np.testing.assert_allclose(result.features, ref.features, rtol=0, atol=1e-11)
    assert result.features[-1] < 0 and result.e_hf_exchange == 0.0
    ctx = IFContext(mol, bool(spin), mol.nelectron)
    correction = get_functional("MoE26").eval_energy(ref.features, ctx)
    assert result.e_tot == pytest.approx(ref.e_classical + correction, abs=1e-10)
