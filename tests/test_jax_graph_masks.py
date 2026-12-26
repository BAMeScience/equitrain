"""Graph validity survives batching, minimal padding, and device splitting."""

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jraph = pytest.importorskip('jraph')
from ase import Atoms

from equitrain.backends.jax_predict import _split_prediction_outputs
from equitrain.backends.jax_utils import split_graphs_for_devices
from equitrain.data.backend_jax import (
    AtomsToGraphs,
    get_graph_mask,
    graph_to_data,
    pad_graphs,
)
from equitrain.data.backend_jax.loaders_impl import _with_graph_id


def _graphs():
    converter = AtomsToGraphs([1], r_max=2.0, dtype=np.float32)
    # The last real graph is an isolated atom, with no bonds or target weight.
    # These properties must not be used to infer padding.
    molecule = Atoms('H2', positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5])
    isolated = Atoms('H', positions=[[2, 0, 0]], cell=[5, 5, 5])
    graphs = [converter.convert(molecule), converter.convert(isolated)]
    graphs[-1].globals.weight[:] = 0
    return graphs


@pytest.mark.parametrize('padding_graphs', [0, 1, 2])
@pytest.mark.parametrize('graph_count', [1, 2])
def test_graph_masks_under_jit(graph_count, padding_graphs):
    graph = jraph.batch_np(_graphs()[:graph_count])
    real_nodes = int(graph.n_node.sum())
    real_edges = int(graph.n_edge.sum())
    if padding_graphs:
        graph = pad_graphs(
            graph,
            n_node=real_nodes + 2,
            n_edge=real_edges + 3,
            n_graph=graph_count + padding_graphs,
        )
    data = jax.jit(lambda g: graph_to_data(g, 1))(graph)
    np.testing.assert_array_equal(
        data['graph_mask'], np.arange(len(graph.n_node)) < graph_count
    )
    np.testing.assert_array_equal(
        data['node_mask'], np.arange(len(graph.nodes.positions)) < real_nodes
    )
    np.testing.assert_array_equal(
        data['edge_mask'], np.arange(len(graph.senders)) < real_edges
    )
    np.testing.assert_array_equal(data['node_attrs'][:, 0], data['node_mask'])


@pytest.mark.parametrize('with_ids', [False, True])
def test_missing_mask_is_rejected_even_with_graph_ids(with_ids):
    graph = _graphs()[0]
    del graph.globals['graph_mask']
    if with_ids:
        graph = _with_graph_id(graph, 0)
    with pytest.raises(ValueError, match='require globals.graph_mask'):
        jax.jit(lambda g: graph_to_data(g, 1))(graph)


def test_incorrect_mask_shape_is_rejected():
    graph = _graphs()[0]
    graph.globals['graph_mask'] = np.ones(2, dtype=bool)
    with pytest.raises(ValueError, match='same shape as n_node'):
        get_graph_mask(graph)


@pytest.mark.parametrize('mask', [np.array([0.5]), np.array([np.nan]), np.array([1])])
def test_non_boolean_masks_are_rejected(mask):
    graph = _graphs()[0]
    graph.globals['graph_mask'] = mask
    with pytest.raises(ValueError, match='boolean dtype'):
        jax.jit(lambda g: graph_to_data(g, 1))(graph)
    with pytest.raises(ValueError, match='boolean dtype'):
        pad_graphs(graph, n_node=3, n_edge=3, n_graph=2)


@pytest.mark.parametrize(
    'graph_ids,error',
    [
        (np.array([-1]), 'nonnegative prediction IDs'),
        (np.array([0.5]), 'signed integer dtype'),
        (np.array([0], dtype=np.uint64), 'signed integer dtype'),
        (np.array([[0]]), 'same shape as n_node'),
    ],
)
def test_invalid_prediction_ids_fail_instead_of_dropping_real_graphs(graph_ids, error):
    graph = _graphs()[0]
    graph.globals['graph_id'] = graph_ids
    with pytest.raises(ValueError, match=error):
        _split_prediction_outputs({'energy': np.array([3.0])}, graph)
    with pytest.raises(ValueError, match=error):
        pad_graphs(graph, n_node=3, n_edge=3, n_graph=2)


def test_incomplete_force_predictions_are_rejected():
    packed = jraph.batch_np(
        [_with_graph_id(graph, i) for i, graph in enumerate(_graphs())]
    )
    padded = pad_graphs(packed, n_node=5, n_edge=5, n_graph=3)
    with pytest.raises(ValueError, match='missing rows for real atoms'):
        _split_prediction_outputs({'forces': np.zeros((2, 3))}, padded)


def test_prediction_filter_accepts_forces_without_padding_rows():
    packed = jraph.batch_np(
        [_with_graph_id(graph, i) for i, graph in enumerate(_graphs())]
    )
    padded = pad_graphs(packed, n_node=5, n_edge=5, n_graph=3)
    ids, outputs = _split_prediction_outputs(
        {'energy': np.array([3.0, 4.0, 0.0]), 'forces': np.ones((3, 3))}, padded
    )
    assert ids == [0, 1]
    np.testing.assert_array_equal(outputs['energy'], [3.0, 4.0])
    assert [force.shape for force in outputs['forces']] == [(2, 3), (1, 3)]


def test_force_row_validation_keeps_offsets_of_masked_graphs():
    molecule, isolated = _graphs()
    skipped = _graphs()[1]
    skipped.globals['graph_mask'][:] = False
    packed = jraph.batch_np(
        [
            _with_graph_id(molecule, 0),
            _with_graph_id(skipped, -1),
            _with_graph_id(isolated, 1),
        ]
    )
    with pytest.raises(ValueError, match='missing rows for real atoms'):
        _split_prediction_outputs({'forces': np.zeros((3, 3))}, packed)
    forces = np.arange(12).reshape(4, 3)
    ids, outputs = _split_prediction_outputs({'forces': forces}, packed)
    assert ids == [0, 1]
    np.testing.assert_array_equal(outputs['forces'][1], forces[3:])


def test_padding_only_predictions_allow_empty_force_rows():
    packed = jraph.batch_np(_graphs())
    packed.globals['graph_mask'][:] = False
    packed.globals['graph_id'] = np.full(2, -1, dtype=np.int64)
    ids, outputs = _split_prediction_outputs(
        {'energy': np.zeros(2), 'forces': np.zeros((0, 3))}, packed
    )
    assert ids == []
    assert outputs == {'energy': [], 'forces': []}


def test_padding_preserves_prediction_ids_and_input_graph():
    packed = jraph.batch_np(
        [_with_graph_id(graph, i) for i, graph in enumerate(_graphs())]
    )
    padded = pad_graphs(packed, n_node=5, n_edge=5, n_graph=4)
    np.testing.assert_array_equal(padded.globals.graph_id, [0, 1, -1, -1])
    np.testing.assert_array_equal(get_graph_mask(padded), [True, True, False, False])
    np.testing.assert_array_equal(packed.globals.graph_id, [0, 1])
    # Existing dummy IDs may be zero; validity comes only from the explicit mask.
    padded.globals.graph_id[2:] = 0
    padded_again = pad_graphs(padded, n_node=6, n_edge=6, n_graph=5)
    np.testing.assert_array_equal(padded_again.globals.graph_id, [0, 1, -1, -1, -1])


def test_explicit_masks_survive_device_splitting():
    graph = jraph.batch_np(_graphs())
    # Splitting three graphs across two devices adds an empty graph. A chunk
    # containing only dummy graphs must stay completely masked.
    graph = pad_graphs(graph, n_node=5, n_edge=5, n_graph=3)
    chunks = split_graphs_for_devices(graph, 2)
    for chunk, expected in zip(chunks, ([True, True], [False, False])):
        data = jax.jit(lambda g: graph_to_data(g, 1))(chunk)
        np.testing.assert_array_equal(data['graph_mask'], expected)
        if not any(expected):
            assert not np.any(data['node_mask'])
            assert not np.any(data['edge_mask'])
