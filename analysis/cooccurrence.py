"""Shared co-occurrence statistics from the manuscript analysis."""
import csv
from collections import Counter
from itertools import product
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    8: '>2 same-region courses', 9: 'Same disease', 10: 'In-field recurrence',
    11: 'Pain indication', 12: 'Second independent disease', 13: 'Malignant indication',
    14: 'Benign indication', 15: 'Lymphoma', 16: 'Head and neck cancer', 17: 'Breast cancer',
    18: 'Prostate cancer', 19: 'Lung cancer', 20: 'Cervical cancer', 21: 'Brain tumor',
    22: 'Gastrointestinal cancer', 23: 'Photons', 24: 'Protons', 25: 'Brachytherapy',
    26: 'Electrons', 27: 'kV photons', 28: 'VMAT / IMRT', 29: 'Stereotactic RT',
    30: 'Lattice RT', 31: 'First total dose', 33: 'First fraction dose',
    35: 'Second fraction dose', 37: 'Surgery', 38: 'Chemotherapy', 39: 'Immunotherapy',
    40: 'Hyperthermia', 41: 'Side effects', 42: 'Improved tumor control',
    47: 'Interval reported', 49: 'Death mentioned', 50: 'Second total dose',
    52: 'Bladder cancer', 53: 'Sarcoma', 54: 'Metastasis', 55: 'Liver cancer',
    58: 'Symptom relief', 59: 'Organ preservation', 60: 'Carbon ions', 61: 'BNCT',
}
DISEASE = [16, 21, 22, 53, 54, 17, 18, 19, 20, 15, 52, 55]
TREATMENT = [23, 24, 25, 26, 27, 28, 29, 30, 37, 38, 39, 40, 60, 61]
CONTEXT = [8, 9, 10, 11, 12, 13, 14]
OUTCOME = [42, 58, 59, 41, 49]
REPORTING = [31, 33, 50, 35, 47]
MIN_GROUP = 15
# Manual review identified these four shortest values as gaps between boosts,
# components of one regimen, or planned fractions.
WITHIN_REGIMEN_INTERVALS = {'35659002', '32201608', '38161920', '18767175'}


def read(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def fisher(a, b, c, d):
    """Two-sided Fisher exact p-value by probability ordering."""
    total, exposed, positive = a + b + c + d, a + b, a + c
    denominator = math.comb(total, exposed)
    observed = math.comb(positive, a) * math.comb(total - positive, b)
    weights = (math.comb(positive, x) * math.comb(total - positive, exposed - x)
               for x in range(max(0, exposed + positive - total), min(exposed, positive) + 1))
    return min(1.0, sum(weight for weight in weights if weight <= observed) / denominator)


def wilson(successes, total):
    rate = successes / total
    z = 1.95996398454
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    radius = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / scale
    return center - radius, center + radius


def contrast(counts):
    a, b, c, d = counts
    if not (a + b and c + d):
        return None
    return a / (a + b) - c / (c + d)


def pair_counts(cohort, x, y):
    counter = Counter((r['label'][x], r['label'][y]) for r in cohort)
    counts = tuple(counter[pair] for pair in [(1, 1), (1, 0), (0, 1), (0, 0)])
    return counts, counter[(1, None)], counter[(0, None)]


def strata_or(cohort, x, y):
    groups = {}
    for record in cohort:
        if record['profile'] is None or record['era'] is None:
            continue
        groups.setdefault((record['profile'], record['era']), []).append(record)
    numerator = denominator = included = groups_used = 0
    for group in groups.values():
        (a, b, c, d), _, _ = pair_counts(group, x, y)
        if min(a + b, c + d) < 5:
            continue
        total = a + b + c + d
        included += total
        groups_used += 1
        numerator += a * d / total
        denominator += b * c / total
    return (numerator / denominator if denominator else None), included, groups_used


def summarize_pair(cohort, x, y, family):
    applicable = [r for r in cohort if r['label'][13] == 1] if {x, y}.intersection(DISEASE) else cohort
    (a, b, c, d), miss1, miss0 = pair_counts(applicable, x, y)
    n1, n0 = a + b, c + d
    n = n1 + n0
    difference = contrast((a, b, c, d))
    tested = min(n1, n0, a + c, b + d) >= MIN_GROUP
    low = high = phi = None
    if n1 and n0:
        p1, p0 = a / n1, c / n0
        l1, u1 = wilson(a, n1)
        l0, u0 = wilson(c, n0)
        low = difference - math.hypot(p1 - l1, u0 - p0)
        high = difference + math.hypot(u1 - p1, p0 - l0)
    if n1 and n0 and a + c and b + d:
        phi = (a * d - b * c) / math.sqrt(n1 * n0 * (a + c) * (b + d))
    all1, all0 = n1 + miss1, n0 + miss0
    missing_low = a / all1 - (c + miss0) / all0 if all1 and all0 else None
    missing_high = (a + miss1) / all1 - c / all0 if all1 and all0 else None
    era_differences = {}
    for era in ('pre-2010', '2010–2019', '2020+'):
        era_counts, _, _ = pair_counts([r for r in applicable if r['era'] == era], x, y)
        era_differences[era] = contrast(era_counts) if min(sum(era_counts[:2]), sum(era_counts[2:])) >= MIN_GROUP else None
    mh, mh_n, mh_k = strata_or(applicable, x, y) if family == 'context_outcomes' and x in TREATMENT else (None, 0, 0)
    return {'family': family, 'x_field': x, 'y_field': y, 'x_label': LABELS[x], 'y_label': LABELS[y],
            'applicable_n': len(applicable), 'paired_n': n, 'both_true': a, 'x_true_y_false': b,
            'x_false_y_true': c, 'both_false': d, 'x_true_y_unresolved': miss1,
            'x_false_y_unresolved': miss0, 'phi': phi, 'difference': difference,
            'difference_low': low, 'difference_high': high,
            'worst_case_low': missing_low, 'worst_case_high': missing_high,
            'p_fisher': fisher(a, b, c, d) if tested else None, 'q_bh': None,
            'difference_pre2010': era_differences['pre-2010'],
            'difference_2010_2019': era_differences['2010–2019'], 'difference_2020_on': era_differences['2020+'],
            'mh_or_by_profile_and_era': mh, 'mh_overlap_n': mh_n, 'mh_strata': mh_k}


def adjust_pvalues(rows):
    for family in sorted({row['family'] for row in rows}):
        ranked = sorted((r for r in rows if r['family'] == family and r['p_fisher'] is not None),
                        key=lambda r: r['p_fisher'])
        running = 1.0
        for rank in range(len(ranked), 0, -1):
            row = ranked[rank - 1]
            running = min(running, row['p_fisher'] * len(ranked) / rank)
            row['q_bh'] = running


def interval_summary(cohort):
    summaries = []
    subsets = {'All parseable': cohort, 'Exclude four reviewed within-regimen gaps': [
        r for r in cohort if r['pmid'] not in WITHIN_REGIMEN_INTERVALS]}
    for subset, members in subsets.items():
        for q in [8, *OUTCOME]:
            yes = [r['months'] for r in members if r['months'] is not None and r['label'][q] == 1]
            no = [r['months'] for r in members if r['months'] is not None and r['label'][q] == 0]
            delta = sum((a > b) - (a < b) for a, b in product(yes, no)) / (len(yes) * len(no)) if yes and no else None
            summaries.append({'subset': subset, 'field': q, 'label': LABELS[q], 'true_n': len(yes), 'false_n': len(no),
                              'true_median_months': statistics.median(yes) if yes else None,
                              'false_median_months': statistics.median(no) if no else None,
                              'rank_biserial': delta})
    return summaries


def shortlisted_sensitivity(cohort, results):
    summaries = []
    selected = [r for r in results if r['family'] == 'context_outcomes'
                and r['q_bh'] is not None and r['q_bh'] < .05]
    for record in selected:
        x, y = record['x_field'], record['y_field']
        applicable = [r for r in cohort if r['label'][13] == 1] if x in DISEASE else cohort
        groups = {'All applicable': applicable}
        for era in ['pre-2010', '2010–2019', '2020+']:
            groups[era] = [r for r in applicable if r['era'] == era]
        if x == 25 and y == 59:
            groups['Malignant, neither prostate nor cervical cancer flagged'] = [
                r for r in applicable if r['label'][13] == 1 and r['label'][18] == r['label'][20] == 0]
        for group, members in groups.items():
            (a, b, c, d), missing_true, missing_false = pair_counts(members, x, y)
            summaries.append({'exposure': LABELS[x], 'outcome': LABELS[y], 'subset': group,
                              'x_true_outcome_true': a, 'x_true_paired': a+b, 'x_true_unresolved': missing_true,
                              'x_false_outcome_true': c, 'x_false_paired': c+d, 'x_false_unresolved': missing_false,
                              'difference': contrast((a, b, c, d))})
    return summaries


