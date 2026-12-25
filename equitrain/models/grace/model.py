"""Native Torch GRACE one- and two-layer adaptations.

Reference: TensorPotential v2_25 presets by Anton Bochkarev and
Yury Lysogorskiy. Academic Software Licence; see LICENSE.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict

import torch
from torch import nn

from .config import Grace2LConfig, GraceConfig, parse_config
from .layers import (
    MLP,
    EquivariantReduce,
    NormalizedLinear,
    RightToLeft,
    ScalarReduce,
    TensorProduct,
    chebyshev_radial,
    spherical_harmonics,
)
from .topology import angular_tables, uncoupled_meta


class GraceModel(nn.Module):
    @classmethod
    def from_json(cls, path):
        with open(path) as handle:
            return cls(json.load(handle))

    def save_config(self, path):
        """Write architecture settings; weights are saved through Torch/Equitrain."""
        with open(path, 'w') as handle:
            json.dump(asdict(self.config), handle, indent=2)
            handle.write('\n')

    def forward(self, bond_vectors, species, centers, neighbors):
        return self.features(bond_vectors, species, centers, neighbors)['atomic_energy']


class Grace1L(GraceModel):
    """Trainable GRACE-1L with native Torch forward and higher derivatives.

    No upstream package is imported. Static angular tables preserve reference
    pruning, ordering, and normalization. This is not a pretrained model loader.
    """

    def __init__(self, config: GraceConfig | dict):
        super().__init__()
        self.config = (
            config if isinstance(config, GraceConfig) else GraceConfig(**config)
        )
        c = self.config
        n_types = len(c.atomic_numbers)
        self.register_buffer(
            'atomic_numbers', torch.tensor(c.atomic_numbers, dtype=torch.long)
        )
        self.register_buffer(
            'atomic_energies', torch.tensor(c.atomic_energies, dtype=torch.float64)
        )
        self.register_buffer('cutoff', torch.tensor(c.r_max, dtype=torch.float64))
        self.register_buffer(
            'l_tile',
            torch.tensor(
                [degree for degree in range(c.lmax + 1) for _ in range(2 * degree + 1)],
                dtype=torch.long,
            ),
        )
        self.embedding = nn.Parameter(torch.randn(n_types, c.embedding_size))
        self.chemical_projection = NormalizedLinear(c.embedding_size, c.n_rad_max)
        self.radial = MLP([c.n_rad_base, *c.radial_hidden, c.n_rad_max * (c.lmax + 1)])
        a_meta = uncoupled_meta(c.lmax)
        tables = angular_tables(c.lmax)
        self.mixers = nn.ModuleDict()
        self.products = nn.ModuleDict()
        self.reducers = nn.ModuleDict(
            {'A': ScalarReduce(a_meta, n_types, c.n_rad_max, c.n_mlp_dens + 1)}
        )
        width = c.prod_func_n_max
        if c.max_order >= 2:
            self.mixers['A1'] = RightToLeft(
                a_meta, a_meta, c.n_rad_max, c.n_rad_max, width
            )
            self.products['AA'] = TensorProduct(tables['AA'])
            self.reducers['AA'] = ScalarReduce(
                tables['AA']['meta'], n_types, width, c.n_mlp_dens + 1
            )
        for order, name, mixer in [(3, 'AAA', 'AA1'), (4, 'AAAA', 'AA2')]:
            if c.max_order >= order:
                self.mixers[mixer] = RightToLeft(
                    tables['AA']['meta'], a_meta, width, c.n_rad_max, width
                )
                self.products[name] = TensorProduct(tables[name])
                self.reducers[name] = ScalarReduce(
                    tables[name]['meta'], n_types, width, c.n_mlp_dens + 1
                )
        self.readout = MLP([c.n_mlp_dens, *c.readout_hidden, 1])
        self.trainable_shift = nn.Parameter(torch.zeros(n_types))

    def features(self, bond_vectors, species, centers, neighbors):
        """Return named intermediates for reference comparisons and diagnostics.

        Vectors point from center i to neighbor j, including periodic shifts.
        Species are model-local indices; each directed neighbor bond appears once.
        """
        c = self.config
        squared_distances = bond_vectors.square().sum(-1)
        if torch.any(squared_distances <= 0):
            raise ValueError('GRACE requires nonzero bond lengths (overlapping atoms).')
        # Match BondLength's fixed regularizer, including in geometry derivatives.
        distances = torch.sqrt(squared_distances + 1e-10)
        basis = chebyshev_radial(distances, self.cutoff, c.n_rad_base, c.cutoff_order)
        radial = self.radial(basis).reshape(-1, c.n_rad_max, c.lmax + 1)[
            ..., self.l_tile
        ]
        angular = spherical_harmonics(bond_vectors / distances.unsqueeze(-1), c.lmax)
        chemical = self.chemical_projection(self.embedding)[species[neighbors]]
        bond_features = radial * angular.unsqueeze(1) * chemical.unsqueeze(-1)
        a = bond_features.new_zeros((species.shape[0], c.n_rad_max, (c.lmax + 1) ** 2))
        a = a.index_add(0, centers, bond_features) / c.avg_n_neigh
        values = {'RadialBasis': basis, 'R': radial, 'Y': angular, 'A': a}
        if c.max_order >= 2:
            values['A1'] = self.mixers['A1'](a, a)
            values['AA'] = self.products['AA'](values['A1'], values['A1'])
        if c.max_order >= 3:
            values['AA1'] = self.mixers['AA1'](values['AA'], a)
            values['AAA'] = self.products['AAA'](values['AA1'], values['A1'])
        if c.max_order >= 4:
            values['AA2'] = self.mixers['AA2'](values['AA'], a)
            values['AAAA'] = self.products['AAAA'](values['AA2'], values['AA2'])
        rho = sum(
            reducer(values[name], species) for name, reducer in self.reducers.items()
        )
        values['rho'] = rho
        raw_energy = rho[:, 0] + self.readout(rho[:, 1:]).squeeze(-1)
        values['atomic_energy'] = (
            c.energy_scale * raw_energy
            + c.energy_shift
            + self.atomic_energies.to(raw_energy.dtype)[species]
            + self.trainable_shift[species]
        )
        return values


class Grace2L(GraceModel):
    """Native GRACE_2LAYER_v2_25 with an equivariant neighbor indicator."""

    def __init__(self, config):
        super().__init__()
        from .two_layer import TwoLayerLayout

        c = self.config = (
            config if isinstance(config, Grace2LConfig) else Grace2LConfig(**config)
        )
        layout = TwoLayerLayout(c)
        types = len(c.atomic_numbers)
        self.register_buffer('atomic_numbers', torch.tensor(c.atomic_numbers))
        self.register_buffer(
            'atomic_energies', torch.tensor(c.atomic_energies, dtype=torch.float64)
        )
        self.register_buffer('cutoff', torch.tensor(c.r_max, dtype=torch.float64))
        self.register_buffer(
            'l_tile', torch.tensor([row[0] for row in uncoupled_meta(c.lmax[0])])
        )
        self.embedding = nn.Parameter(torch.randn(types, c.embedding_size))
        self.projections = nn.ModuleList(
            NormalizedLinear(c.embedding_size, width) for width in c.n_rad_max
        )
        self.radials = nn.ModuleList(
            MLP([c.n_rad_base, *c.radial_hidden, width * (c.lmax[0] + 1)])
            for width in c.n_rad_max
        )
        self.mixers = nn.ModuleDict(
            {
                k: RightToLeft(left, right, n, n, n)
                for k, (left, right, n) in layout.mixes.items()
            }
        )
        self.products = nn.ModuleDict(
            {k: TensorProduct(t) for k, t in layout.tables.items()}
        )
        self.reductions = nn.ModuleDict(
            {
                name: nn.ModuleDict(
                    {
                        src: EquivariantReduce(indices, n, m, types if typed else 0)
                        for src, (indices, n, m, typed) in specs.items()
                    }
                )
                for name, specs in layout.reductions.items()
            }
        )
        self.scales = nn.ParameterList(
            nn.Parameter(torch.zeros(1, c.n_mlp_dens + i, 1)) for i in range(2)
        )
        self.readout = MLP([c.n_mlp_dens, *c.readout_hidden, 1], activation=torch.tanh)
        self.trainable_shift = nn.Parameter(torch.zeros(types))

    def features(self, bond_vectors, species, centers, neighbors):
        from .two_layer import two_layer_features

        c = self.config
        squared = bond_vectors.square().sum(-1)
        if torch.any(squared <= 0):
            raise ValueError('GRACE requires nonzero bond lengths (overlapping atoms).')
        distance = torch.sqrt(squared + 1e-10)
        values = {
            'RadialBasis': chebyshev_radial(
                distance, self.cutoff, c.n_rad_base, c.cutoff_order
            ),
            'Y': spherical_harmonics(bond_vectors / distance[:, None], c.lmax[0]),
        }

        def radial(i, basis):
            return self.radials[i](basis).reshape(
                len(distance), c.n_rad_max[i], c.lmax[0] + 1
            )[..., self.l_tile]

        def aggregate(x):
            return (
                x.new_zeros((len(species), *x.shape[1:])).index_add(0, centers, x)
                / c.avg_n_neigh
            )

        def reduce(name, values):
            return sum(
                op(values[src], species) for src, op in self.reductions[name].items()
            )

        def normalize(i, x):
            part = x if i else x[:, 1:]
            scaled = (
                part
                * torch.rsqrt(part.square().mean(1, keepdim=True) + 1e-10)
                * self.scales[i]
            )
            return scaled if i else torch.cat((x[:, :1], scaled), dim=1)

        return two_layer_features(
            c,
            values,
            species,
            neighbors,
            self.embedding,
            radial,
            lambda i, z: self.projections[i](z),
            aggregate,
            lambda name, x, y: self.mixers[name](x, y),
            lambda name, x, y: self.products[name](x, y),
            reduce,
            normalize,
            self.readout,
            self.atomic_energies.to(self.embedding.dtype)[species]
            + self.trainable_shift[species],
        )


def load_json_model(path):
    with open(path) as handle:
        config = parse_config(json.load(handle))
    return Grace2L(config) if isinstance(config, Grace2LConfig) else Grace1L(config)
