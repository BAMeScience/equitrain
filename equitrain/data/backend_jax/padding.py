"""Shared padding and explicit graph validity for all JAX execution paths."""

from collections.abc import Mapping

import jraph
import numpy as np


def _global_value(graph: jraph.GraphsTuple, key: str):
    globals_attr = graph.globals
    return (
        globals_attr.get(key)
        if isinstance(globals_attr, Mapping)
        else getattr(globals_attr, key, None)
    )


def get_graph_mask(graph: jraph.GraphsTuple):
    """Return the required per-graph validity array without guessing from counts."""
    mask = _global_value(graph, 'graph_mask')
    if mask is None:
        raise ValueError(
            'JAX graphs require globals.graph_mask. '
            'Build graphs with AtomsToGraphs or graph_from_configuration.'
        )
    if getattr(mask, 'shape', None) != graph.n_node.shape:
        raise ValueError('globals.graph_mask must have the same shape as n_node.')
    if mask.dtype != np.dtype(bool):
        raise ValueError('globals.graph_mask must have boolean dtype.')
    return mask


def get_graph_ids(graph: jraph.GraphsTuple) -> np.ndarray | None:
    """Validate optional ordering IDs at a host padding or prediction boundary."""
    graph_ids = _global_value(graph, 'graph_id')
    if graph_ids is None:
        return None
    graph_ids = np.asarray(graph_ids)
    if graph_ids.shape != graph.n_node.shape:
        raise ValueError('globals.graph_id must have the same shape as n_node.')
    if not np.issubdtype(graph_ids.dtype, np.signedinteger):
        raise ValueError('globals.graph_id must have signed integer dtype.')
    mask = np.asarray(get_graph_mask(graph))
    if np.any(graph_ids[mask] < 0):
        raise ValueError('Real graphs require nonnegative prediction IDs.')
    return graph_ids


def pad_graphs(
    graph: jraph.GraphsTuple, *, n_node: int, n_edge: int, n_graph: int
) -> jraph.GraphsTuple:
    """Pad a host batch, keeping validity flags and optional prediction IDs aligned.

    Jraph fills the validity flags of new graphs with False. Prediction IDs need
    a separate sentinel because zero is a valid ID for a real structure.
    """
    get_graph_mask(graph)
    graph_ids = get_graph_ids(graph)
    padded = jraph.pad_with_graphs(graph, n_node=n_node, n_edge=n_edge, n_graph=n_graph)
    globals_attr = padded.globals
    if graph_ids is not None:
        graph_ids = np.asarray(_global_value(padded, 'graph_id')).copy()
        graph_ids[~np.asarray(get_graph_mask(padded))] = -1
        if isinstance(globals_attr, Mapping):
            globals_attr = type(globals_attr)(globals_attr)
            globals_attr['graph_id'] = graph_ids
        else:
            globals_attr = globals_attr._replace(graph_id=graph_ids)
        padded = padded._replace(globals=globals_attr)
    return padded
