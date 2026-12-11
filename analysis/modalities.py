"""Describe treatment and outcome labels in the adjudicated/DeepInfra corpus."""
import csv
from itertools import product

from explore import e, load_cohort, screen

HERE = e.ROOT / 'outputs'
OUT = HERE / 'modality_analysis'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RT = [29, 23, 25, 28, 24, 26, 27, 60, 61, 30]
COTREATMENTS = [q for q in e.TREATMENT if q not in RT]
OUTCOMES = [41, 42, 58, 59, 49]
TOXICITIES = {43: 'Soft-tissue or bone necrosis', 56: 'Fistula',
              57: 'Tissue fibrosis', 44: 'Carotid blowout'}
NAMES = {**e.LABELS, **TOXICITIES, 29: 'Stereotactic RT', 28: 'VMAT/IMRT',
         61: 'Boron neutron capture therapy', 30: 'Lattice RT'}
BOOL = {'TRUE': 1, 'FALSE': 0}


def write(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(k, n):
    return round(100 * k / n, 3) if n else None


def percent(value):
    return round(100 * value, 3) if value is not None else None


def proportions(cohort, x, y):
    (a, b, c, d), miss1, miss0 = e.pair_counts(cohort, x, y)
    n1, n0 = a + b, c + d
    low1, high1 = e.wilson(a, n1) if n1 else (None, None)
    low0, high0 = e.wilson(c, n0) if n0 else (None, None)
    return {
        'label_true_n': n1 + miss1, 'label_false_n': n0 + miss0,
        'label_unresolved_n': len(cohort) - n1 - n0 - miss1 - miss0,
        'outcome_true_with_label_n': a, 'resolved_outcome_with_label_n': n1,
        'unresolved_outcome_with_label_n': miss1, 'with_label_pct': pct(a, n1),
        'with_label_ci_low_pct': percent(low1), 'with_label_ci_high_pct': percent(high1),
        'outcome_true_without_label_n': c, 'resolved_outcome_without_label_n': n0,
        'unresolved_outcome_without_label_n': miss0, 'without_label_pct': pct(c, n0),
        'without_label_ci_low_pct': percent(low0), 'without_label_ci_high_pct': percent(high0),
        'difference_pp': percent(e.contrast((a, b, c, d))),
    }


def treatment_outcomes(cohort, prior):
    strata = [('All eligible reports', cohort)]
    strata.extend((NAMES[q], [r for r in cohort if r['label'][q] == 1]) for q in e.DISEASE)
    rows = []
    for (name, records), x, y in product(strata, RT + COTREATMENTS, OUTCOMES):
        summary = proportions(records, x, y)
        pair = prior['context_outcomes', x, y] if records is cohort else {}
        if pair:
            assert pair['both_true'] == summary['outcome_true_with_label_n']
            assert pair['x_false_y_true'] == summary['outcome_true_without_label_n']
            assert pair['paired_n'] == (summary['resolved_outcome_with_label_n']
                                       + summary['resolved_outcome_without_label_n'])
        rows.append({
            'disease_subset': name, 'subset_n': len(records),
            'treatment_type': 'Radiotherapy' if x in RT else 'Co-treatment',
            'treatment': NAMES[x], 'outcome_label': NAMES[y], **summary,
            'difference_ci_low_pp': percent(pair.get('difference_low')),
            'difference_ci_high_pp': percent(pair.get('difference_high')),
            'fisher_p_existing_family': pair.get('p_fisher'),
            'bh_q_existing_family': pair.get('q_bh'),
        })
    return rows


def toxicity_subtypes(cohort):
    # Subtype prompts were asked only when the general side-effects label was TRUE.
    reported = [r for r in cohort if r['label'][41] == 1]
    source_labels = {r['PMID']: {q: BOOL.get(r[f'Q{q}']) for q in TOXICITIES}
                     for r in e.read(e.ROOT / 'outputs/selected_corpus.csv')}
    enriched = [{**r, 'label': {**r['label'], **source_labels[r['pmid']]}} for r in reported]
    assert len(enriched) == 73
    expected = {43: 12, 56: 8, 57: 2, 44: 1}
    assert all(sum(r['label'][q] == 1 for r in enriched) == total for q, total in expected.items())
    return [{'side_effects_positive_subset_n': len(enriched), 'treatment': NAMES[x],
             'specific_side_effect': NAMES[y], **proportions(enriched, x, y)}
            for x, y in product(RT + COTREATMENTS, TOXICITIES)]


def disease_treatments(prior):
    rows = []
    for x, y in product(e.DISEASE, RT + COTREATMENTS):
        r = prior['disease_treatment', x, y]
        a, b, c, d = (r[k] for k in ('both_true', 'x_true_y_false', 'x_false_y_true', 'both_false'))
        rows.append({
            'disease': NAMES[x], 'treatment': NAMES[y], 'malignant_reports_n': r['applicable_n'],
            'both_labels_true_n': a, 'resolved_treatment_with_disease_n': a + b,
            'unresolved_treatment_with_disease_n': r['x_true_y_unresolved'],
            'treatment_with_disease_pct': pct(a, a + b),
            'treatment_without_disease_n': c, 'resolved_treatment_without_disease_n': c + d,
            'treatment_without_disease_pct': pct(c, c + d),
            'disease_among_treatment_n': a + c, 'disease_among_treatment_pct': pct(a, a + c),
            'difference_pp': percent(r['difference']), 'phi': r['phi'],
            'bh_q_existing_family': r['q_bh'],
        })
    return rows


def save(fig, stem):
    for extension in ('png', 'svg'):
        fig.savefig(OUT / f'{stem}.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def side_effects_figure(overall):
    rows = [r for r in overall if r['outcome_label'] == 'Side effects'
            and r['treatment_type'] == 'Radiotherapy' and r['resolved_outcome_with_label_n'] >= 15]
    rows.sort(key=lambda r: r['with_label_pct'])
    fig, ax = plt.subplots(figsize=(11, 5.1))
    fig.subplots_adjust(left=.25, right=.75, top=.76, bottom=.24)
    fig.text(.065, .92, 'Side effects reported by radiotherapy modality', fontsize=19, weight='bold')
    fig.text(.065, .85, '415 eligible case report abstracts  •  pointwise 95% Wilson intervals', fontsize=11)
    for i, row in enumerate(rows):
        for key, offset, color in [('with', .13, '#0c776f'), ('without', -.13, '#61748d')]:
            val = row[f'{key}_label_pct']
            low, high = (row[f'{key}_label_ci_{bound}_pct'] for bound in ('low', 'high'))
            ax.errorbar(val, i + offset, xerr=[[val - low], [high - val]], fmt='o', color=color,
                        lw=2, capsize=3)
            n = row[f'outcome_true_{key}_label_n']
            total = row[f'resolved_outcome_{key}_label_n']
            ax.text(1.05, i + offset, f'{n}/{total} ({val:.1f}%)', color=color,
                    transform=ax.get_yaxis_transform(), va='center', fontsize=10)
    ax.set_yticks(range(len(rows)), [r['treatment'] for r in rows])
    ax.set(xlim=(0, 75), ylim=(-.55, len(rows)-.45), xlabel='Share of reports with side effects flagged (%)')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce5ea')
    ax.spines[['top', 'right']].set_visible(False)
    ax.scatter([], [], color='#0c776f', label='Modality label TRUE')
    ax.scatter([], [], color='#61748d', label='Modality label FALSE')
    ax.legend(loc='lower center', bbox_to_anchor=(.50, -.36), ncol=2, frameon=False)
    fig.text(.065, .025, 'Shown for modalities with ≥15 resolved reports in the TRUE group. '
             'Modalities can overlap and may refer to any course.', fontsize=9, color='#425766')
    save(fig, 'side_effects_by_modality')


def heatmap(stem, title, subtitle, footnote, data, row_names, col_names):
    fig, ax = plt.subplots(figsize=(12.6, 3.5 + .42 * len(row_names)))
    fig.subplots_adjust(left=.235, right=.90, top=.78, bottom=.15)
    fig.text(.055, .94, title, fontsize=19, weight='bold')
    fig.text(.055, .875, subtitle, fontsize=10.5, color='#425766')
    img = ax.imshow([[np.nan if v is None else v for _, _, v in row] for row in data],
                    vmin=0, vmax=100, cmap='GnBu', aspect='auto')
    img.cmap.set_bad('#e6e9eb')
    ax.set_xticks(range(len(col_names)), col_names, fontsize=9)
    ax.set_yticks(range(len(row_names)), row_names, fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.set_xticks(np.arange(len(col_names) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(row_names) + 1) - .5, minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', length=0)
    for i, row in enumerate(data):
        for j, (k, n, value) in enumerate(row):
            s = f'{k}/{n}\n{value:.0f}%' if n else '—'
            ax.text(j, i, s, va='center', ha='center', fontsize=9,
                    color='white' if value is not None and value >= 63 else '#162d3d')
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(img, ax=ax, fraction=.035, pad=.03, label='Share of reports (%)')
    fig.text(.055, .055, footnote, fontsize=9, color='#425766')
    save(fig, stem)


def main():
    OUT.mkdir(exist_ok=True)
    cohort = load_cohort()
    prior = {(r['family'], r['x_field'], r['y_field']): r for r in screen(cohort)}
    outcome_rows = treatment_outcomes(cohort, prior)
    toxicity_rows = toxicity_subtypes(cohort)
    disease_rows = disease_treatments(prior)
    write('treatment_outcomes.csv', outcome_rows)
    write('specific_side_effects.csv', toxicity_rows)
    write('disease_treatments.csv', disease_rows)
    overall = [r for r in outcome_rows if r['disease_subset'] == 'All eligible reports']
    side_effects_figure(overall)
    outcomes = {(r['treatment'], r['outcome_label']): r for r in overall}
    rows = [NAMES[q] for q in RT if outcomes[NAMES[q], 'Side effects']['label_true_n'] >= 15]
    grid = [[(r['outcome_true_with_label_n'], r['resolved_outcome_with_label_n'], r['with_label_pct'])
             for r in (outcomes[name, NAMES[q]] for q in OUTCOMES)] for name in rows]
    heatmap('outcome_reporting_by_modality', 'Reported outcomes by radiotherapy modality',
            '415 eligible case report abstracts  •  cells show positive / resolved outcomes among modality-positive reports',
            'Modalities overlap and may refer to any course. Only modalities flagged in ≥15 reports are shown.',
            grid, rows, ['Side effects', 'Improved\ntumor control', 'Symptom relief', 'Organ preservation', 'Death mentioned'])
    pairs = {(r['disease'], r['treatment']): r for r in disease_rows}
    disease_counts = {NAMES[q]: sum(r['label'][q] == 1 for r in cohort) for q in e.DISEASE}
    diseases = sorted((name for name, n in disease_counts.items() if n >= 15),
                      key=disease_counts.get, reverse=True)
    grid = [[(r['both_labels_true_n'], r['resolved_treatment_with_disease_n'], r['treatment_with_disease_pct'])
             for r in (pairs[disease, name] for name in rows)] for disease in diseases]
    heatmap('modality_use_by_disease', 'Radiotherapy modalities reported by disease type',
            '386 reports with a malignant indication  •  cells show positive / resolved modality labels within each disease group',
            'Disease groups and modalities can overlap. Shown for disease groups and modalities with at least 15 reports.',
            grid, diseases, rows)
    print('Disease-by-modality strata with at least 15 reports carrying the modality label:',
          sum(r['disease_subset'] != 'All eligible reports'
              and r['outcome_label'] == 'Side effects' and r['treatment_type'] == 'Radiotherapy'
              and r['label_true_n'] >= 15 for r in outcome_rows))
    print(f'{len(cohort)} reports, {len(outcome_rows)} outcome comparisons, '
          f'{len(toxicity_rows)} specific side-effect comparisons, {len(disease_rows)} disease–treatment comparisons.')


if __name__ == '__main__':
    main()
