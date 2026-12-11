"""Plot selected label co-occurrences in the DeepInfra corpus."""

from explore import HERE, e

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_figure():
    estimates = {(int(r['x_field']), int(r['y_field'])): r
                 for r in e.read(HERE / 'pairwise_results.csv')}
    pairs = [
        (28, 59, 'VMAT/IMRT  ·  Organ preservation'),
        (18, 59, 'Prostate cancer  ·  Organ preservation'),
        (24, 41, 'Protons  ·  Side effects'),
        (25, 59, 'Brachytherapy  ·  Organ preservation'),
        (37, 49, 'Surgery  ·  Death mentioned'),
        (21, 29, 'Brain tumor  ·  Stereotactic RT'),
        (42, 58, 'Improved tumor control  ·  Symptom relief'),
        (31, 50, 'First-course dose reported  ·  Second-course dose reported'),
    ]
    ink, muted, teal = '#1a2d3d', '#4f6473', '#11786c'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': ink,
                         'axes.labelcolor': ink, 'xtick.color': muted, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(15, 7.5))
    fig.subplots_adjust(left=.375, right=.74, bottom=.19, top=.77)
    fig.text(.05, .94, 'Co-occurring labels in reirradiation case reports', fontsize=22, weight='bold', va='top')
    fig.text(.05, .868, 'Selected associations across 415 eligible reports.',
             color=muted, fontsize=12, va='top')
    ax.axvline(0, color='#92a4b2', lw=1.3)
    ax.grid(axis='x', color='#dce5ea')
    ax.set_axisbelow(True)
    for i, (x, y, _) in enumerate(pairs):
        if i % 2 == 0:
            ax.axhspan(i - .48, i + .48, color='#f2f6f8', zorder=0)
        row = estimates[x, y]
        point, low, high = (100 * float(row[k]) for k in ('difference', 'difference_low', 'difference_high'))
        ax.errorbar(point, i, xerr=[[point - low], [high - point]], fmt='o',
                    ms=6, lw=1.5, capsize=3, color=teal, zorder=4)
        a, b, c, d = (int(row[k]) for k in ('both_true', 'x_true_y_false', 'x_false_y_true', 'both_false'))
        ax.text(1.045, i, f'{a}/{a+b} vs {c}/{c+d}', transform=ax.get_yaxis_transform(),
                va='center', fontsize=11, color=ink)
        q = float(row['q_bh'])
        q_label = '<0.001' if q < .001 else f'{q:.5f}' if .0499 < q < .0501 else f'{q:.3f}'
        ax.text(1.49, i, q_label, transform=ax.get_yaxis_transform(), va='center', fontsize=11, color=muted)
    ax.set_yticks(range(len(pairs)), [label for _, _, label in pairs], fontsize=10.5)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.set_ylim(len(pairs) - .48, -.52)
    ax.set_xlim(-20, 80)
    ax.set_xticks([-20, 0, 20, 40, 60, 80])
    ax.set_xlabel('Difference in share with the second label TRUE (percentage points)', labelpad=12)
    for x, heading in [(1.045, 'First label TRUE vs FALSE'), (1.49, 'q')]:
        ax.text(x, 1.035, heading, transform=ax.transAxes, color=muted, fontsize=10, weight='bold')
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#dce5ea')
    fig.text(.05, .041,
             'Dots and whiskers show percentage-point differences and pointwise 95% intervals. Each pair uses resolved labels.\n'
             'The q values are adjusted within comparison families. Dose labels indicate whether total dose was reported.',
             color=muted, fontsize=10.5, linespacing=1.5)
    for suffix in ('png', 'svg'):
        fig.savefig(HERE / f'cooccurrence_comparison.{suffix}', dpi=240, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    make_figure()
