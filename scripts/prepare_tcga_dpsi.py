#!/usr/bin/env python3
"""Pool per-sample PSI numerator/denominator by TCGA cohort or matched patient."""
import argparse
import csv
from collections import defaultdict

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('psi', help='get_psi CSV (patient mode must be grouped by event_id)')
    parser.add_argument('metadata', help='TCGA_paired.tsv')
    parser.add_argument('output', help='Output TSV')
    parser.add_argument('--level', choices=['cohort', 'patient'], default='cohort')
    args = parser.parse_args()
    meta = pd.read_csv(args.metadata, sep='\t').drop_duplicates('sample_id')
    mapping = meta.set_index('sample_id')[['clinical_case_id', 'experiment', 'group']].to_dict('index')
    short_mapping = {key.split('_')[0].strip(): val for key, val in mapping.items()}
    if args.level == 'patient':
        for key in short_mapping:
            vals = {str(v['clinical_case_id']) for k, v in mapping.items() if k.split('_')[0].strip() == key}
            if len(vals) > 1: raise ValueError(f'Ambiguous shortened sample ID: {key}')
    storage = defaultdict(lambda: [0., 0., 0., 0.])
    columns = ['event_id', 'experiment', 'tumor_num', 'tumor_denom', 'normal_num', 'normal_denom',
               'tumor_psi', 'normal_psi', 'dpsi']
    if args.level == 'patient': columns = ['clinical_case_id', 'event_id', 'cohort'] + columns[2:]
    with open(args.psi, newline='') as source, open(args.output, 'w', newline='') as target:
        reader = csv.DictReader(line for line in source if not line.startswith('#'))
        writer = csv.DictWriter(target, fieldnames=columns, delimiter='\t')
        writer.writeheader()
        seen, current = set(), None
        def flush():
            for key, (tn, td, nn, nd) in storage.items():
                event, cohort, patient = key
                threshold = 15 if args.level == 'cohort' else 10
                if td <= threshold or nd <= threshold: continue
                tp, np = tn / td, nn / nd
                if tp == np: continue
                row = dict(event_id=event, experiment=cohort.split('-')[-1] if args.level == 'cohort' else cohort,
                           tumor_num=tn, tumor_denom=td, normal_num=nn, normal_denom=nd,
                           tumor_psi=tp, normal_psi=np, dpsi=tp-np)
                if args.level == 'patient':
                    row['clinical_case_id'] = patient
                    row['cohort'] = row.pop('experiment')
                writer.writerow(row)
        for row in reader:
            sample, event = row['sample_id'].strip(), row['event_id'].strip()
            info = mapping.get(sample)
            if info is None and args.level == 'patient': info = short_mapping.get(sample.split('_')[0].strip())
            if info is None: continue
            if info['group'] not in ['tumor', 'normal']: raise ValueError(f"Unknown tissue group: {info['group']}")
            if args.level == 'patient' and current is not None and current != event:
                flush(); storage.clear(); seen.add(current)
                if event in seen: raise ValueError('Patient mode requires rows grouped by event_id.')
            current = event
            try: num, denom = float(row['num'] or 0), float(row['denom'] or 0)
            except ValueError: continue
            patient = info['clinical_case_id'] if args.level == 'patient' else ''
            offset = 0 if info['group'] == 'tumor' else 2
            values = storage[(event, info['experiment'], patient)]
            values[offset] += num
            values[offset + 1] += denom
        flush()
    print(f'Saved {args.level}-level ΔPSI to {args.output}')


if __name__ == '__main__':
    main()
