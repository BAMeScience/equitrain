"""Generate GRACE-2L angular contractions from TensorPotential (ASL, see LICENSE.md)."""

import argparse
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def generate(upstream, output):
    path = upstream / 'tensorpotential/functions/couplings.py'
    spec = importlib.util.spec_from_file_location('reference', path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    real = [[ell, (-1) ** ell] for ell in range(5)]
    full = [[ell, p] for ell in range(5) for p in (-1, 1) if ell or p == 1]
    columns = ['l', 'm', 'hist', 'parity', 'sum_of_ls']
    result = {}
    for degree in range(5):

        def meta(parities):
            return pd.DataFrame(
                [
                    [ell, m, '', p, ell]
                    for ell, p in parities
                    if ell <= degree
                    for m in range(-ell, ell + 1)
                ],
                columns=columns,
            )

        def product(left, right, limit, parity, equal=False, legacy=True):
            return reference.real_coupling_metainformation(
                A=left,
                B=right,
                lmax=degree,
                Lmax=limit,
                keep_parity=parity,
                is_A_B_equal=equal,
                normalize=True,
                legacy_format=legacy,
                optimize_ms_comb=legacy,
            )

        a, b = meta(real), meta(full)
        aa = product(a, a, degree, real, True)
        bb = product(b, b, degree, full + [[0, -1]], True)
        tables = {
            'AAA': product(aa, a, 4, real),
            'AAAA': product(aa, aa, 1, real, True),
            'YI': product(a, a, 4, full, legacy=False),
            'BB': bb,
            'BBB': product(bb, b, 0, real),
            'BBBB': product(bb, bb, 0, real, True),
        }
        result[str(degree)] = {
            name: {
                'meta': frame[columns].values.tolist(),
                'left': np.concatenate(frame.left_inds).tolist(),
                'right': np.concatenate(frame.right_inds).tolist(),
                'coefficients': np.concatenate(frame.cg_list).tolist(),
                'output': [i for i, row in frame.iterrows() for _ in row.cg_list],
            }
            for name, frame in tables.items()
        }
    output.write_bytes(
        gzip.compress(json.dumps(result, separators=(',', ':')).encode(), mtime=0)
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    generate(args.upstream, args.output)
