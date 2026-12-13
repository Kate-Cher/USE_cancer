#!/usr/bin/env python3
"""Extract weighted numerator/denominator for catalog events from pyIPSA J6/S6 files."""
import argparse
import glob
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd


def read_counts(args):
    path, ids = args
    # The original reader uses the basename before the first dot as the sample ID.
    sample = Path(path).name.split('.')[0]
    counts = pd.read_csv(path, sep='\t', header=None, usecols=[0, 1], names=['long_id', sample])
    return ids.merge(counts, on='long_id', how='left').fillna({sample: 0}).set_index('long_id')


def collect(paths, ids, threads):
    files = sorted({f for path in paths for f in glob.glob(path)})
    if not files:
        raise ValueError(f'No input files matched: {paths}')
    ids = pd.DataFrame({'long_id': pd.Series(ids).drop_duplicates()})
    with ProcessPoolExecutor(max_workers=threads) as pool:
        matrices = list(pool.map(read_counts, [(f, ids) for f in files]))
    matrix = pd.concat(matrices, axis=1)
    if matrix.columns.duplicated().any():
        raise ValueError('Duplicate sample IDs among input files.')
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', required=True, help='Event catalog TSV')
    parser.add_argument('-j', required=True, nargs='+', help='J6 files or patterns')
    parser.add_argument('-s', nargs='+', default=[], help='S6 files or patterns')
    parser.add_argument('-o', required=True, help='Output PSI CSV')
    parser.add_argument('-t', type=int, default=1)
    parser.add_argument('--step', type=int, default=1000, help='Accepted for compatibility with the original command')
    parser.add_argument('--event', nargs='+', default=['event_id'])
    parser.add_argument('--groupcol', default='transcript_biotype')
    parser.add_argument('--numerator', default='nonsense_mediated_decay')
    args = parser.parse_args()
    catalog = pd.read_csv(args.c, sep='\t')
    is_junction = catalog.jtype.str.startswith('j')
    junctions = collect(args.j, catalog.loc[is_junction, 'long_id'], args.t)
    if args.s:
        sites = collect(args.s, catalog.loc[~is_junction, 'long_id'], args.t)
        common = [sample for sample in junctions.columns if sample in sites.columns]
        if not common:
            raise ValueError('No sample IDs occur in both J6 and S6 inputs.')
        counts = pd.concat([junctions[common], sites[common]])
    else:
        counts = junctions
    samples = list(counts.columns)
    data = catalog.merge(counts.reset_index(), on='long_id', how='inner')
    data[samples] = data[samples].fillna(0).mul(data.coef, axis=0)
    data['_group'] = data[args.groupcol].eq(args.numerator).map({True:'num', False:'other'})
    data = data.groupby([*args.event, '_group'], observed=True)[samples].sum().reset_index()
    data = data.melt(id_vars=[*args.event, '_group'], var_name='sample_id', value_name='count')
    data = data.pivot(index=[*args.event, 'sample_id'], columns='_group', values='count').reset_index().fillna(0)
    for col in ['num', 'other']:
        if col not in data: data[col] = 0.0
    data['denom'] = data['num'] + data['other']
    data = data[[*args.event, 'sample_id', 'num', 'denom']]
    with open(args.o, 'w') as f:
        f.write('# get_psi.py: weighted catalog counts from pyIPSA J6/S6\n')
        for k, v in vars(args).items():
            f.write(f'# {k}: {v}\n')
        data.to_csv(f, index=True)
    print(f'Saved {len(data):,} event/sample rows to {args.o}')


if __name__ == '__main__':
    main()
