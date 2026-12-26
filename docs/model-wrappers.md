# Model Wrappers

Model wrappers adapt backend-specific model objects to Equitrain's common
training, evaluation, and prediction interfaces.

See [API Reference](api-reference.md#torch-model-wrappers) for generated
reference entries for the import-safe Torch wrapper classes and fine-tuning
adapters.

## Supported Wrappers

| Wrapper | Backends | Model Artifact |
| --- | --- | --- |
| `mace` | Torch, JAX | Torch MACE model file or JAX bundle. |
| `sevennet` | Torch | SevenNet model/checkpoint. |
| `orb` | Torch | ORB model object or checkpoint. |
| `ani` | Torch, JAX | TorchANI model/checkpoint or JAX-native ANI bundle. |
| `m3gnet` | Torch, JAX | MatGL-backed Torch model or JAX-native M3GNet bundle. |
| `grace` | Torch, JAX | Native GRACE-1L and GRACE-2L Torch configuration/model or JAX bundle (ASL). |

See [Native GRACE-1L and GRACE-2L](grace.md) for its supported architecture, training from
scratch, validation commands, and license.

## JAX graph batches

Training, evaluation, streaming prediction, and the ASE calculator pass padded
graph batches to JAX models. They share the `pad_graphs` helper in
`equitrain.data.backend_jax`. The calculator retains node, edge, and graph
capacities across calls, growing them to powers of two when needed to limit JIT
recompilation. Prediction results contain only the original structures and atoms.

Every graph carries a boolean `globals.graph_mask` array: real graphs are `True`
and padding is `False`. `AtomsToGraphs` and `graph_from_configuration` supply this
metadata, and padding preserves it. Graph conversion, losses, statistics, and
prediction filtering use the same explicit mask. Missing or non-boolean masks
are rejected;
node counts and prediction IDs are not used to infer validity. Custom graph
producers must provide the mask with the same shape as `n_node`. The graph
adapter derives `node_mask` and `edge_mask` for model wrappers.

Streaming prediction additionally requires a signed integer `globals.graph_id`
array shaped like `n_node`, with a nonnegative ID for each real structure. The
padding helper assigns `-1` to masked graphs; malformed IDs raise an error
instead of silently dropping structures from the results.

## MACE

For MACE, use the companion
[`mace-model`](https://github.com/bamescience/mace-model) repository for model
definition, initialization, conversion, and foundation-model export. Use
Equitrain for preprocessing, training, fine-tuning, checkpointing, evaluation,
and prediction.

JAX MACE uses a bundle containing `config.json` and `params.msgpack`. The
resource helper at `resources/models/mace-jax/convert_foundation_to_jax.py`
converts supported Torch MACE foundation models into this format.

## ORB

Install the ORB extra:

```bash
pip install 'equitrain[orb]'
```

The ORB resource directory contains example code and a configuration
sketch:

- `resources/models/orb/README.md`
- `resources/models/orb/orb_config.yaml`

## ANI

Torch ANI uses TorchANI models/checkpoints directly and requires the `ani`
extra:

```bash
pip install 'equitrain[torch,ani]'
```

The helper at `resources/models/ani/ani-initial-model.py` exports one of the
available TorchANI pretrained model families to an Equitrain-compatible
checkpoint.

JAX ANI is separate: it uses a JAX-native ANI-like bundle and does not load
TorchANI checkpoints directly. See [JAX Bundles](jax-bundles.md).

## M3GNet

Torch M3GNet uses MatGL:

```bash
pip install 'equitrain[m3gnet]'
```

The resource directory contains example code and a configuration sketch:

- `resources/models/m3gnet/README.md`
- `resources/models/m3gnet/m3gnet-config.yaml`

JAX M3GNet uses a JAX-native bundle and does not load MatGL Torch checkpoints
directly. See [JAX Bundles](jax-bundles.md).
