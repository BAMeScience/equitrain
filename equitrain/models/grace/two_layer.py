"""Angular layouts and instruction ordering for GRACE_2LAYER_v2_25 (ASL)."""

import gzip
import json
from functools import lru_cache
from importlib.resources import files

from .topology import angular_tables, groups, uncoupled_meta


@lru_cache(maxsize=1)
def _tables():
    data = files(__package__).joinpath('couplings_2l.json.gz').read_bytes()
    return json.loads(gzip.decompress(data))


def _restrict(table, degree, right_size=None):
    # Every term in one output channel has the same right angular degree.
    remap = {}
    result = {key: [] for key in table}
    for i, out in enumerate(table['output']):
        row = table['meta'][out]
        if row[0] > degree or (
            right_size is not None and table['right'][i] >= right_size
        ):
            continue
        if out not in remap:
            remap[out] = len(result['meta'])
            result['meta'].append(row)
        result['output'].append(remap[out])
        for key in ('left', 'right', 'coefficients'):
            result[key].append(table[key][i])
    return result


def reduce_layout(source, target):
    index = {(ell, m, p): i for i, (ell, m, _, p, _) in enumerate(target)}
    src, dst, tile = [], [], []
    count = 0
    for (ell, p, _), rows in sorted(
        groups(source).items(), key=lambda item: (item[0][1], *item[0])
    ):
        if (ell, 0, p) in index:
            src.extend(rows)
            dst.extend(index[ell, source[i][1], p] for i in rows)
            tile.extend([count] * len(rows))
            count += 1
    return src, dst, tile, count, len(target)


class TwoLayerLayout:
    def __init__(self, c):
        first, second = c.lmax
        ind = c.indicator_lmax
        a = uncoupled_meta(first)
        b = [
            [ell, m, '', p, ell]
            for ell in range(second + 1)
            for p in (-1, 1)
            if ell or p == 1
            for m in range(-ell, ell + 1)
        ]
        indicator = uncoupled_meta(ind)
        f, s = _tables()[str(first)], _tables()[str(second)]
        self.tables = {'YI': _restrict(f['YI'], second, len(indicator))}
        self.mixes = {}
        self.reductions = {}
        meta = {
            'A': a,
            'B': b,
            'B0': a,
            'I1': indicator,
            'YI': self.tables['YI']['meta'],
        }
        for base, width in zip(('A', 'B'), c.prod_func_n_max, strict=True):
            for order in range(2, c.max_order + 1):
                name = base * order
                left = base if order == 2 else base * 2
                self.mixes[left + str(max(1, order - 2))] = (
                    meta[left],
                    meta[base],
                    width,
                )
                if base == 'B':
                    table = s[name]
                elif order == 2:
                    table = angular_tables(first)['AA']
                else:
                    table = _restrict(f[name], ind if order == 3 else min(ind, 1))
                self.tables[name] = table
                meta[name] = table['meta']

        def reduction(name, sources, target, n_in, n_out, typed):
            self.reductions[name] = {
                k: (reduce_layout(meta[k], target), width, n_out, typed)
                for k, width in zip(sources, n_in, strict=True)
            }

        scalar = uncoupled_meta(0)
        for i, base in enumerate(('A', 'B')):
            sources = [base * k for k in range(1, c.max_order + 1)]
            widths = [c.prod_func_n_max[i]] * len(sources)
            reduction(f'I_out_{i}', sources, scalar, widths, c.n_mlp_dens + 1, True)
            if i == 0:
                reduction('I1', sources, indicator, widths, 12, True)
        reduction('I', ['I1'], indicator, [12], c.n_rad_max[1], False)
        reduction(
            'B', ['YI', 'B0'], b, [c.n_rad_max[1]] * 2, c.prod_func_n_max[1], False
        )


def correlation(values, base, order, mix, product):
    x = values[base]
    if order >= 2:
        y = values[base + '1'] = mix(base + '1', x, x)
        values[base * 2] = product(base * 2, y, y)
    for k in range(3, order + 1):
        name = base * 2 + str(k - 2)
        y = values[name] = mix(name, values[base * 2], x)
        values[base * k] = product(base * k, y, x if k == 3 else y)


def two_layer_features(
    c,
    values,
    species,
    neighbors,
    embedding,
    radial,
    project,
    aggregate,
    mix,
    product,
    reduce,
    normalize,
    readout,
    shifts,
):
    def neighbor_basis(i, radial_name, base):
        r = values[radial_name] = radial(i, values['RadialBasis'])
        ry = r * values['Y'][:, None, :]
        chemical = project(i, embedding)[species[neighbors]]
        values[base] = aggregate(ry * chemical[:, :, None])
        return ry

    neighbor_basis(0, 'R', 'A')
    correlation(values, 'A', c.max_order, mix, product)
    values['I1'] = reduce('I1', values)
    values['I'] = reduce('I', values)
    values['I_out_0'] = reduce('I_out_0', values)
    values['I_out_0_LN'] = normalize(0, values['I_out_0'])

    ry = neighbor_basis(1, 'R1', 'B0')
    values['YI'] = aggregate(product('YI', ry, values['I'][neighbors]))
    values['B'] = reduce('B', values)
    correlation(values, 'B', c.max_order, mix, product)
    values['I_out_1'] = reduce('I_out_1', values)
    values['I_1_LN'] = normalize(1, values['I_out_1'])
    rho = (values['I_out_0_LN'] + values['I_1_LN'])[:, :, 0]
    raw = rho[:, 0] + readout(rho[:, 1:])[:, 0]
    values['atomic_energy'] = c.energy_scale * raw + c.energy_shift + shifts
    return values
