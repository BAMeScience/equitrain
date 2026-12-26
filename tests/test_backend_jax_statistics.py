from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch_geometric

pytest.importorskip('jax', reason='JAX runtime is required for JAX backend tests.')

from equitrain.data.atomic import AtomicNumberTable
from equitrain.data.backend_jax import AtomsToGraphs, pad_graphs
from equitrain.data.backend_jax.statistics import (
    compute_statistics as compute_statistics_jax,
)
from equitrain.data.backend_torch.statistics import (
    compute_statistics as compute_statistics_torch,
)
from equitrain.data.format_hdf5 import HDF5GraphDataset
from equitrain.data.statistics_data import Statistics


def test_backend_jax_statistics_matches_torch():
    data_dir = Path(__file__).with_name('data')
    train_file = data_dir / 'train.h5'
    stats = Statistics.load(data_dir / 'statistics.json')

    with HDF5GraphDataset(
        train_file,
        r_max=stats.r_max,
        atomic_numbers=stats.atomic_numbers,
    ) as dataset:
        torch_loader = torch_geometric.loader.DataLoader(
            dataset=dataset,
            batch_size=2,
            shuffle=False,
            drop_last=False,
        )
        torch_avg, torch_mean, torch_rms = compute_statistics_torch(
            torch_loader,
            stats.atomic_energies,
            stats.atomic_numbers,
        )

    jax_z_table = AtomicNumberTable(list(stats.atomic_numbers))
    converter = AtomsToGraphs(
        atomic_numbers=jax_z_table,
        r_max=stats.r_max,
        niggli_reduce=False,
    )
    graphs = converter.convert_file(train_file)
    jax_avg, jax_mean, jax_rms = compute_statistics_jax(
        graphs,
        stats.atomic_energies,
        stats.atomic_numbers,
    )

    assert np.isclose(jax_avg, torch_avg, rtol=1e-6, atol=1e-6)
    assert np.isclose(jax_mean, torch_mean, rtol=1e-6, atol=1e-6)
    assert np.isclose(jax_rms, torch_rms, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('padding_graphs', [1, 2])
def test_statistics_ignore_padding_with_positive_node_counts(padding_graphs):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5])
    atoms.calc = SinglePointCalculator(
        atoms, energy=3.0, forces=np.ones((2, 3)), stress=np.zeros(6)
    )
    converter = AtomsToGraphs([1], r_max=2.0)
    graph = converter.convert(atoms)
    padded = pad_graphs(graph, n_node=6, n_edge=7, n_graph=1 + padding_graphs)
    expected = compute_statistics_jax([graph], {1: 0.0}, [1])
    actual = compute_statistics_jax([padded], {1: 0.0}, [1])
    np.testing.assert_allclose(expected, [1.0, 1.5, 1.0])
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize('padded', [False, True])
def test_isolated_atom_statistics_are_finite(padded):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms = Atoms('H', positions=[[0, 0, 0]], cell=[5, 5, 5])
    atoms.calc = SinglePointCalculator(
        atoms, energy=2.0, forces=np.ones((1, 3)), stress=np.zeros(6)
    )
    graph = AtomsToGraphs([1], r_max=2.0).convert(atoms)
    if padded:
        graph = pad_graphs(graph, n_node=3, n_edge=2, n_graph=2)
    np.testing.assert_allclose(
        compute_statistics_jax([graph], {1: 0.0}, [1]), [0.0, 2.0, 1.0]
    )
