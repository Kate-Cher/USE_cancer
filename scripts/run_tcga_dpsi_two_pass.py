"""Pooled tumor-normal ΔPSI by event/cohort, legacy two-pass BB LRT.

Input: paired TSV with clinical_case_id, event_id, cohort, tumor_num,
tumor_denom, normal_num, normal_denom. Stored PSI/dpsi columns are ignored.
Each retained patient contributes both tissues; pairing is used to select
rows, but is not modelled in the pooled statistical test.
Rho and BH are estimated separately for each cohort, using test_dpsi from
dpsi_testing.py unchanged (including pseudocounts and p>0.5 second pass).
Fractional counts are accepted as in the legacy method.

Defaults: positive coverage in both tissues of a patient; pooled denom >=20
in each tissue. Events with both pooled numerators zero are excluded by the
legacy test. No default effect-size cutoff. Input is read in chunks.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .dpsi_testing import test_dpsi
except ImportError:
    from dpsi_testing import test_dpsi

KEYS = ['cohort', 'event_id']
COUNTS = ['tumor_num', 'tumor_denom', 'normal_num', 'normal_denom']
REQUIRED = ['clinical_case_id', *KEYS, *COUNTS]


def pool_counts(path, chunksize=200000, min_pair_denom=0, cohorts=None):
    pooled = None
    hashes = []
    total = excluded = selected = 0
    for i, chunk in enumerate(pd.read_csv(path, sep='\t', comment='#',
                                         usecols=REQUIRED, chunksize=chunksize), 1):
        total += len(chunk)
        if cohorts:
            chunk = chunk[chunk.cohort.isin(cohorts)].copy()
        if chunk.empty:
            continue
        selected += len(chunk)
        if chunk[['clinical_case_id', *KEYS]].isna().any().any():
            raise ValueError(f'Chunk {i}: missing patient/event/cohort identifiers.')
        # Check duplicate patient/event/cohort keys across chunk boundaries too.
        hashes.append(pd.util.hash_pandas_object(
            chunk[['clinical_case_id', *KEYS]], index=False).to_numpy())
        v = chunk[COUNTS].to_numpy(float)
        if (not np.isfinite(v).all() or (v < 0).any()
                or (v[:, 0] > v[:, 1]).any() or (v[:, 2] > v[:, 3]).any()):
            raise ValueError(f'Chunk {i}: require finite 0 <= num <= denom in both tissues.')
        keep = ((chunk.tumor_denom > 0) & (chunk.normal_denom > 0)
                & (chunk.tumor_denom >= min_pair_denom)
                & (chunk.normal_denom >= min_pair_denom))
        excluded += int((~keep).sum())
        chunk = chunk.loc[keep].copy()
        if not chunk.empty:
            chunk['n_pairs'] = 1
            part = chunk.groupby(KEYS, observed=True)[[*COUNTS, 'n_pairs']].sum()
            pooled = part if pooled is None else pd.concat([pooled, part]).groupby(
                level=KEYS, observed=True).sum()
        if i % 5 == 0:
            print(f'Read {total:,} rows; excluded patient-event pairs {excluded:,}', flush=True)
    if hashes:
        all_hashes = np.concatenate(hashes)
        if len(np.unique(all_hashes)) != len(all_hashes):
            raise ValueError('Duplicate clinical_case_id/event_id/cohort keys; do not pool duplicate rows.')
    if pooled is None or pooled.empty:
        raise ValueError('No patient-event pairs after filtering.')
    pooled['n_pairs'] = pooled.n_pairs.astype(int)
    print(f'Input rows {total:,}; selected {selected:,}; excluded pairs {excluded:,}; '
          f'pooled event-cohort pairs {len(pooled):,}', flush=True)
    return pooled.reset_index()


def main(args):
    pooled = pool_counts(args.counts_path, args.chunksize, args.min_pair_denom, args.cohort)
    if args.save_pooled:
        pooled.to_csv(args.save_pooled, sep='\t', index=False, compression='infer')
    results, summaries = [], []
    for cohort, group in pooled.groupby('cohort', sort=True):
        covered = (group.tumor_denom >= args.min_denom) & (group.normal_denom >= args.min_denom)
        both_zero = (group.tumor_num == 0) & (group.normal_num == 0)
        eligible = group.loc[covered & ~both_zero]
        print(f'{cohort}: pooled events {len(group)}, low coverage {(~covered).sum()}, '
              f'both numerators zero {(covered & both_zero).sum()}, testing {len(eligible)}', flush=True)
        summary = {'cohort': cohort, 'pooled_events': len(group),
                   'low_coverage': int((~covered).sum()),
                   'both_numerators_zero': int((covered & both_zero).sum()),
                   'tested': len(eligible), 'significant': 0, 'rho': np.nan}
        if not eligible.empty:
            res, rho = test_dpsi(
                eligible, 'normal_num', 'normal_denom', 'tumor_num', 'tumor_denom',
                min_denom=args.min_denom, alpha=args.alpha,
                dpsi_cutoff=args.dpsi_cutoff, reestimate_rho=True)
            res = res.rename(columns={'psi_1': 'normal_psi', 'psi_2': 'tumor_psi'}).drop(
                columns=['denom_1', 'denom_2']).reset_index()
            res = res.merge(eligible[['event_id', *COUNTS, 'n_pairs']],
                            on='event_id', validate='one_to_one')
            res.insert(0, 'cohort', cohort)
            res['rho'] = rho
            results.append(res)
            summary.update(significant=int(res.significant.sum()), rho=rho)
            print(f'  significant {summary["significant"]}, rho={rho:.6g}', flush=True)
        summaries.append(summary)
    columns = ['cohort', 'event_id', 'dpsi', 'p', 'padj', *COUNTS,
               'tumor_psi', 'normal_psi', 'n_pairs', 'lr', 'rho', 'significant']
    out = pd.concat(results, ignore_index=True)[columns] if results else pd.DataFrame(columns=columns)
    out.to_csv(args.out_path, sep='\t', index=False, compression='infer')
    pd.DataFrame(summaries).to_csv(str(args.out_path)+'.summary.tsv', sep='\t', index=False)
    print(f'Saved {args.out_path}: {len(out):,} event-cohort pairs, '
          f'{int(out.significant.sum()):,} significant', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('counts_path', type=Path)
    parser.add_argument('out_path', type=Path)
    parser.add_argument('--chunksize', type=int, default=200000)
    parser.add_argument('--min-denom', type=float, default=20,
                        help='Minimum pooled coverage in EACH tissue (default 20).')
    parser.add_argument('--min-pair-denom', type=float, default=0,
                        help='Minimum coverage in EACH tissue of a patient; positive coverage always required.')
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--dpsi-cutoff', type=float, default=0,
                        help='Additional absolute effect filter for significant flag (default 0).')
    parser.add_argument('--cohort', action='append', help='Optional cohort, e.g. TCGA-BRCA; repeat to select several.')
    parser.add_argument('--save-pooled', type=Path, help='Optional pre-test pooled counts TSV[.gz], including zero events.')
    args = parser.parse_args()
    if (args.chunksize <= 0 or args.min_denom <= 0 or args.min_pair_denom < 0
            or args.dpsi_cutoff < 0 or not 0 < args.alpha < 1):
        parser.error('Require chunksize>0, min-denom>0, min-pair-denom>=0, dpsi-cutoff>=0, 0<alpha<1.')
    main(args)
