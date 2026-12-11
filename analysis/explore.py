"""Screen abstract-label co-occurrences in the DeepInfra corpus."""
from collections import Counter
import csv
import hashlib
from itertools import combinations, product
import re

import cooccurrence as e

HERE = e.ROOT / 'outputs'
SOURCE = HERE / 'selected_corpus.csv'
FAMILIES = {
    'context_outcomes': list(product([*e.CONTEXT, *e.DISEASE, *e.TREATMENT], e.OUTCOME)),
    'disease_treatment': list(product(e.DISEASE, e.TREATMENT)),
    'treatment_cooccurrence': list(combinations(e.TREATMENT, 2)),
    'outcome_cooccurrence': list(combinations(e.OUTCOME, 2)),
    'reporting_cooccurrence': list(combinations(e.REPORTING, 2)),
}
CHECK_PAIRS = [
    ('context_outcomes', 25, 59), ('context_outcomes', 24, 41),
    ('context_outcomes', 37, 49), ('disease_treatment', 21, 29),
    ('outcome_cooccurrence', 42, 58), ('outcome_cooccurrence', 42, 59),
    ('reporting_cooccurrence', 31, 50), ('reporting_cooccurrence', 33, 35),
]


def write(name, records):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_cohort():
    cohort = []
    for record in e.read(SOURCE):
        assert all(record[f'Q{q}'] == 'TRUE' for q in range(1, 5))
        labels = {q: {'TRUE': 1, 'FALSE': 0}.get(record[f'Q{q}']) for q in e.LABELS}
        if labels[13] != 1:
            labels.update(dict.fromkeys(e.DISEASE))
        year = int(record['year'])
        era = 'pre-2010' if year < 2010 else '2010–2019' if year < 2020 else '2020+'
        disease_profile = tuple(labels[q] for q in (16, 21, 22, 53, 54))
        profile = None
        if labels[13] == 0:
            profile = 'benign/nonmalignant'
        elif labels[13] == 1 and None not in disease_profile:
            profile = disease_profile
        interval = re.fullmatch(r'(\d+(?:[.,]\d+)?)\s*([DWMY])', record['Q48'].strip().upper())
        months = None
        if labels[47] == 1 and interval:
            units = {'D': 12 / 365.25, 'W': 84 / 365.25, 'M': 1, 'Y': 12}
            months = float(interval[1].replace(',', '.')) * units[interval[2]] or None
        cohort.append({'label': labels, 'pmid': record['PMID'], 'source': record['source'],
                       'era': era, 'profile': profile, 'months': months})
    assert len(cohort) == len({r['pmid'] for r in cohort}) == 415
    assert Counter(r['source'] for r in cohort) == {'DeepInfra': 397, 'Adjudicated reference': 18}
    assert sum(r['months'] is not None for r in cohort) == 174
    return cohort


def screen(cohort):
    results = [e.summarize_pair(cohort, x, y, family)
               for family, pairs in FAMILIES.items() for x, y in pairs]
    e.adjust_pvalues(results)
    return results


def reporting_profile(cohort):
    """Count reports with each combination of the five reporting flags."""
    flag_names = ('first_total', 'first_fraction', 'second_total', 'second_fraction', 'interval')
    profiles = Counter(tuple(r['label'][q] for q in e.REPORTING) for r in cohort)
    labels = {1: 'TRUE', 0: 'FALSE', None: 'Unresolved'}
    return [{**dict(zip(flag_names, (labels[x] for x in profile))),
             'reports': n, 'percent_of_corpus': 100 * n / len(cohort)}
            for profile, n in profiles.most_common()]


def reporting_by_era(cohort):
    groups = {'All reports': cohort}
    groups.update({era: [r for r in cohort if r['era'] == era]
                   for era in ('pre-2010', '2010–2019', '2020+')})
    rows = []
    for group, members in groups.items():
        flags = [r['label'] for r in members]
        rows.append({
            'subset': group, 'reports': len(flags),
            'both_total_doses': sum(r[31] == r[50] == 1 for r in flags),
            'both_doses_per_fraction': sum(r[33] == r[35] == 1 for r in flags),
            'both_total_doses_and_interval': sum(r[31] == r[50] == r[47] == 1 for r in flags),
            'all_five_flags': sum(all(r[q] == 1 for q in e.REPORTING) for r in flags),
            'all_five_false': sum(all(r[q] == 0 for q in e.REPORTING) for r in flags),
            'any_flag_unresolved': sum(any(r[q] is None for q in e.REPORTING) for r in flags),
        })
    return rows


def main():
    new = load_cohort()
    new_rows = screen(new)
    lookup = {(r['family'], r['x_field'], r['y_field']): r for r in new_rows}
    model_labeled = [r for r in new if r['source'] == 'DeepInfra']
    adjudicated = [r for r in new if r['source'] == 'Adjudicated reference']
    checks = dict.fromkeys([*CHECK_PAIRS, *[
        (r['family'], r['x_field'], r['y_field']) for r in new_rows
        if r['family'] == 'context_outcomes' and r['q_bh'] is not None and r['q_bh'] < .05
    ]])
    comparisons = []
    for family, x, y in checks:
        comparisons.append({'subset': 'Combined corpus', **lookup[family, x, y]})
        comparisons.append({'subset': 'Model-labeled reports',
                            **e.summarize_pair(model_labeled, x, y, family)})
        row = e.summarize_pair(adjudicated, x, y, family)
        comparisons.append({'subset': 'Adjudicated reports', **row})
    write('pairwise_results.csv', new_rows)
    write('source_sensitivity.csv', comparisons)
    write('reporting_profiles.csv', reporting_profile(new))
    write('reporting_by_era.csv', reporting_by_era(new))
    intervals = e.interval_summary(new)
    removed = sum(r['pmid'] in e.WITHIN_REGIMEN_INTERVALS and r['months'] is not None for r in new)
    for r in intervals:
        if r['subset'] != 'All parseable':
            r['subset'] = f'Exclude {removed} reviewed within-regimen gaps with values'
    write('interval_summary.csv', intervals)
    write('era_sensitivity.csv', e.shortlisted_sensitivity(new, new_rows))
    print('Cohort', len(new), Counter(r['era'] for r in new))
    print('Source SHA-256', hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    for family in FAMILIES:
        tested = [r for r in new_rows if r['family'] == family and r['q_bh'] is not None]
        hits = sorted((r for r in tested if r['q_bh'] < .05), key=lambda r: r['p_fisher'])
        print(family, len(tested), len(hits))
        for r in hits:
            print(r['x_label'], '|', r['y_label'], r['both_true'],
                  f"{r['difference'] * 100:+.1f} pp, q={r['q_bh']:.4g}")


if __name__ == '__main__':
    main()
