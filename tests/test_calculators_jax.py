from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('jax', reason='JAX is required for jax calculator tests.')
pytest.importorskip('flax', reason='Flax is required for jax calculator tests.')
pytest.importorskip('jraph', reason='jraph is required for jax calculator tests.')
pytest.importorskip('ase', reason='ASE is required for calculator tests.')

import jax.numpy as jnp  # noqa: E402
from ase import Atoms  # noqa: E402

import equitrain.calculators.jax_wrapper as jax_calculators  # noqa: E402
from equitrain.backends.jax_utils import ModelBundle  # noqa: E402


class _DummyAniModule:
    def apply(self, variables, inputs):
        del variables
        coords = inputs['coordinates']
        energy = jnp.sum(coords**2, axis=(1, 2))
        forces = -2.0 * coords
        return {'energy': energy, 'forces': forces}


def _build_dummy_bundle() -> ModelBundle:
    return ModelBundle(
        config={
            'atomic_numbers': [1, 8],
            'r_max': 3.0,
            'wrapper_name': 'ani',
        },
        params={},
        module=_DummyAniModule(),
    )


def test_jax_wrapper_predictor_predict():
    predictor = jax_calculators.JaxWrapperPredictor(
        model=_build_dummy_bundle(),
        model_wrapper='ani',
        device='cpu',
        batch_size=8,
        require_forces=True,
    )
    atoms = [
        Atoms(numbers=[1, 1], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        Atoms(numbers=[8, 1], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]),
    ]
    energies, forces = predictor.predict(atoms, require_forces=True)

    np.testing.assert_allclose(np.asarray(energies), np.array([1.0, 4.0], dtype=float))
    assert forces is not None
    assert len(forces) == 2
    assert forces[0].shape == (2, 3)
    assert forces[1].shape == (2, 3)


def test_build_jax_ase_calculator():
    calc = jax_calculators.build_jax_ase_calculator(
        model=_build_dummy_bundle(),
        model_wrapper='ani',
        device='cpu',
        batch_size=4,
    )
    atoms = Atoms(numbers=[1, 1], positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    assert isinstance(float(energy), float)
    assert forces.shape == (2, 3)


@pytest.mark.parametrize('require_forces', [False, True])
def test_padded_predictor_trims_partial_batches_and_handles_isolated_atoms(
    require_forces,
):
    predictor = jax_calculators.JaxWrapperPredictor(
        model=_build_dummy_bundle(),
        model_wrapper='ani',
        device='cpu',
        batch_size=2,
        require_forces=require_forces,
    )
    structures = [
        Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]]),
        Atoms('OH2', positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        Atoms('H', positions=[[2, 0, 0]]),
    ]
    batches = []
    compiled = predictor._predict_fn

    def record(params, graph):
        batches.append(graph)
        return compiled(params, graph)

    predictor._predict_fn = record
    energies, forces = predictor.predict(structures, require_forces=require_forces)
    np.testing.assert_allclose(energies, [1, 2, 4])
    assert len(batches) == 2
    for batch, count in zip(batches, [2, 1]):
        np.testing.assert_array_equal(
            batch.globals.graph_mask, np.arange(len(batch.n_node)) < count
        )
        assert batch.nodes.positions.shape == batches[0].nodes.positions.shape
        assert batch.senders.shape == batches[0].senders.shape
        assert batch.n_node.shape == batches[0].n_node.shape
    if require_forces:
        assert len(forces) == len(structures)
        for actual, structure in zip(forces, structures):
            np.testing.assert_allclose(actual, -2 * structure.positions)
    else:
        assert forces is None
    assert predictor.predict([], require_forces=require_forces) == (
        [],
        [] if require_forces else None,
    )


def test_predictor_reuses_compilation_and_grows_capacity(monkeypatch):
    traces = []
    original = _DummyAniModule.apply

    def record_trace(module, variables, inputs):
        traces.append(inputs['coordinates'].shape)
        return original(module, variables, inputs)

    monkeypatch.setattr(_DummyAniModule, 'apply', record_trace)
    predictor = jax_calculators.JaxWrapperPredictor(
        model=_build_dummy_bundle(), model_wrapper='ani', device='cpu'
    )
    small = Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]])
    medium = Atoms('H3', positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    large = Atoms('H5', positions=np.arange(15).reshape(5, 3) * 0.1)
    for structure in [medium, small]:
        predictor.predict([structure], require_forces=False)
    assert len(traces) == 1
    predictor.predict([large], require_forces=False)
    assert len(traces) == 2
    predictor.predict([small], require_forces=False)
    assert len(traces) == 2
