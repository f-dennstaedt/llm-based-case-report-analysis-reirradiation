"""Plot Kaplan–Meier curves for observed reirradiation intervals."""
from collections import Counter

from explore import HERE, e, load_cohort, write

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
import numpy as np

INK, MUTED, TEAL, BLUE = '#182d3d', '#496074', '#08796d', '#506b96'
XMIN, XMAX = .2, 700
TICKS = [.2, 1, 6, 12, 48, 120, 600]
SUBGROUPS = [
    ('Treatment history and indication', [
        (8, 'Same-region course count', 'More than two', 'Exactly two'),
        (9, 'Same disease indication', 'Same disease', 'Label FALSE'),
        (10, 'In-field recurrence', 'Flagged', 'Label FALSE'),
    ]),
    ('Disease labels in reports with a malignant indication', [
        (21, 'Brain tumor', 'Flagged', 'Label FALSE'),
        (54, 'Metastasis', 'Flagged', 'Label FALSE'),
        (16, 'Head and neck cancer', 'Flagged', 'Label FALSE'),
    ]),
    ('Treatments mentioned', [
        (37, 'Surgery', 'Flagged', 'Label FALSE'),
        (29, 'Stereotactic radiotherapy', 'Flagged', 'Label FALSE'),
        (28, 'VMAT/IMRT', 'Flagged', 'Label FALSE'),
    ]),
    ('Reported outcomes', [
        (42, 'Improved tumor control', 'Flagged', 'Label FALSE'),
        (41, 'Side effects', 'Flagged', 'Label FALSE'),
        (59, 'Organ preservation', 'Flagged', 'Label FALSE'),
    ]),
]


def setup(ax):
    ax.set_xscale('log')
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(0, 1.03)
    ax.xaxis.set_major_locator(FixedLocator(TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f'{t:g}'))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis='y', color='#dce5eb')
    ax.set_axisbelow(True)


def curve(values):
    """With complete observation the KM product telescopes to the share remaining."""
    times = sorted(Counter(values).items())
    n = len(values)
    remaining = np.r_[n, n - np.cumsum([count for _, count in times]), 0]
    xs = np.array([XMIN, *[time for time, _ in times], XMAX])
    return xs, remaining / n, remaining


def km_median(values):
    return sorted(values)[(len(values) - 1) // 2]


def save(fig, stem):
    for extension in ('png', 'svg'):
        fig.savefig(HERE / f'{stem}.{extension}', dpi=240, facecolor='white')
    plt.close(fig)


def overall(values):
    n = len(values)
    median = km_median(values)
    q1, q3 = np.percentile(values, [25, 75])
    xs, fraction, remaining = curve(values)
    bands = np.array([e.wilson(int(count), n) for count in remaining])
    fig, ax = plt.subplots(figsize=(11.6, 7.3))
    fig.subplots_adjust(left=.13, right=.955, top=.79, bottom=.28)
    fig.text(.055, .95, 'Time between radiotherapy courses', fontsize=23, weight='bold', va='top')
    fig.text(.055, .876, f'Kaplan–Meier curve for {n} eligible reports with an observed interval',
             fontsize=12, color=MUTED, va='top')
    setup(ax)
    ax.fill_between(xs, bands[:, 0], bands[:, 1], step='post', color=TEAL, alpha=.14, linewidth=0)
    ax.step(xs, fraction, where='post', color=TEAL, lw=2.7)
    ax.hlines(.5, XMIN, median, color=MUTED, lw=1, linestyles=':')
    ax.vlines(median, 0, .5, color=MUTED, lw=1, linestyles=':')
    ax.text(.97, .92, f'Median {median:g} months\nInterquartile range {q1:g}–{q3:g} months',
            ha='right', va='top', transform=ax.transAxes, fontsize=11, linespacing=1.5,
            bbox={'facecolor': 'white', 'edgecolor': '#dce5eb', 'boxstyle': 'round,pad=.55'})
    ax.set_ylabel('Share of reported intervals longer than t')
    ax.set_xlabel('Interval t in months (log scale)', labelpad=8)
    ax.text(-.025, -.28, 'Intervals > t', transform=ax.transAxes, ha='right', va='center',
            fontsize=9.3, color=MUTED, clip_on=False)
    for t in TICKS:
        ax.text(t, -.28, str(sum(v > t for v in values)), transform=ax.get_xaxis_transform(),
                ha='center', va='center', fontsize=9.3, color=INK, clip_on=False)
    fig.text(.055, .055,
             'Shading shows pointwise 95% Wilson intervals. The curve uses observed intervals without censoring.\n'
             'Three reviewed gaps within a regimen were excluded. Abstracts without a usable interval are outside the analysis.',
             fontsize=9.5, color=MUTED, linespacing=1.5)
    save(fig, 'interval_km_overall')
    return {'panel': 'Overall', 'group': 'All observed intervals', 'n': n, 'km_median_months': median,
            'sample_q1_months': q1, 'sample_q3_months': q3}


def subgroups(records):
    fig, axes = plt.subplots(4, 3, figsize=(16.2, 16.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.97, top=.845, bottom=.105, hspace=.64, wspace=.24)
    fig.text(.054, .974, 'Reported treatment intervals by subgroup', fontsize=24, weight='bold', va='top')
    fig.text(.054, .933, f'{len(records)} observed intervals across the eligible corpus. Each panel uses resolved subgroup labels.',
             fontsize=12, color=MUTED, va='top')
    table = []
    for row, (section, panels) in enumerate(SUBGROUPS):
        for col, (q, heading, yes, no) in enumerate(panels):
            ax = axes[row, col]
            setup(ax)
            ax.set_title(heading, loc='left', fontsize=12.5, weight='bold', pad=9)
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.tick_params(axis='x', labelbottom=True, labelsize=9)
            ax.tick_params(axis='y', labelsize=9)
            for value, label, color, style in [(1, yes, TEAL, '-'), (0, no, BLUE, '--')]:
                vals = [r['months'] for r in records if r['label'][q] == value]
                median = km_median(vals)
                q1, q3 = np.percentile(vals, [25, 75])
                xs, fraction, _ = curve(vals)
                ax.step(xs, fraction, where='post', color=color, linestyle=style, lw=2,
                        label=f'{label} (n={len(vals)}, median {median:g} mo)')
                table.append({'panel': heading, 'group': label, 'n': len(vals), 'km_median_months': median,
                              'sample_q1_months': q1, 'sample_q3_months': q3})
            ax.legend(loc='lower left', fontsize=8.3, frameon=False, handlelength=2.1)
        first = axes[row, 0].get_position()
        fig.text(first.x0, first.y1 + .042, section, color=TEAL, fontsize=11, weight='bold')
    fig.supylabel('Share of reported intervals longer than t', x=.023, y=.475, fontsize=12)
    fig.supxlabel('Interval t in months (log scale)', y=.064, fontsize=12)
    fig.text(.054, .028,
             'Groups can overlap across panels. Labels marked FALSE may reflect a detail that the abstract did not mention.\n'
             'Curves describe the reported intervals. All intervals are observed and three reviewed gaps within a regimen were excluded.',
             fontsize=9.8, color=MUTED, linespacing=1.5)
    save(fig, 'interval_km_subgroups')
    return table


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.edgecolor': '#dce5eb', 'xtick.color': MUTED,
                         'ytick.color': INK, 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False})
    cohort = load_cohort()
    records = [r for r in cohort if r['months'] is not None and r['pmid'] not in e.WITHIN_REGIMEN_INTERVALS]
    values = [r['months'] for r in records]
    assert len(values) == 171 and min(values) > XMIN and max(values) < XMAX
    write('interval_km_summary.csv', [overall(values), *subgroups(records)])


if __name__ == '__main__':
    main()
