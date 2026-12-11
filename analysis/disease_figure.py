"""Render disease–treatment, reporting, and interval figures for the eligible corpus."""

from explore import HERE, e, load_cohort

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

INK, MUTED, TEAL, RUST, BLUE = '#172d3d', '#4d6373', '#08796d', '#a04b38', '#49668a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
                     'axes.labelcolor': INK, 'axes.edgecolor': '#dce4e9', 'xtick.color': MUTED,
                     'ytick.color': INK, 'svg.fonttype': 'none', 'axes.spines.top': False,
                     'axes.spines.right': False})


def title(fig, heading, subtitle):
    fig.text(.055, .947, heading, fontsize=21, weight='bold', va='top')
    fig.text(.055, .877, subtitle, fontsize=11.5, color=MUTED, va='top')


def save(fig, stem, note):
    fig.text(.055, .045, note, fontsize=9.6, color=MUTED, va='bottom', linespacing=1.45)
    for suffix in ('png', 'svg'):
        fig.savefig(HERE / f'{stem}.{suffix}', dpi=240, facecolor='white')
    plt.close(fig)


def heatmap(ax, matrix, rows, cols, annotations, cmap, norm, dark_cells):
    img = ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(len(cols)), cols, fontsize=10)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0, pad=9)
    ax.set_xticks(np.arange(len(cols) + 1) - .5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - .5, minor=True)
    ax.tick_params(which='minor', length=0)
    ax.grid(which='minor', color='white', linewidth=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (i, j), label in annotations.items():
        ax.text(j, i, label, ha='center', va='center', fontsize=10,
                color='white' if dark_cells(i, j) else INK, weight='bold' if '*' in label else 'normal')
    return img


def disease_figure(results):
    disease = [21, 54, 16, 53, 22, 17, 19, 18, 15, 20]
    treatments = [29, 25, 37, 23, 38, 28, 24]
    matrix = np.full((len(disease), len(treatments)), np.nan)
    labels = {}
    for i, x in enumerate(disease):
        for j, y in enumerate(treatments):
            row = results['disease_treatment', x, y]
            if row['q_bh']:
                matrix[i, j] = float(row['phi'])
                labels[i, j] = row['both_true'] + ('*' if float(row['q_bh']) < .05 else '')
            else:
                labels[i, j] = '·'
    cmap = LinearSegmentedColormap.from_list('direction', [RUST, '#f8faf9', TEAL])
    cmap.set_bad('#e9eef2')
    fig, ax = plt.subplots(figsize=(12.5, 7.5))
    fig.subplots_adjust(left=.22, right=.95, top=.81, bottom=.20)
    title(fig, 'Which treatments co-occur with each disease label?',
          '386 reports with a malignant indication. Disease and treatment categories can overlap.')
    cols = ['Stereotactic\nRT', 'Brachytherapy', 'Surgery', 'Photons', 'Chemotherapy', 'VMAT/IMRT', 'Protons']
    img = heatmap(ax, matrix, [e.LABELS[x] for x in disease], cols, labels, cmap,
                  TwoSlopeNorm(0, -.40, .40), lambda i, j: abs(matrix[i, j]) >= .30)
    colorbar = fig.colorbar(img, ax=ax, shrink=.87, pad=.022)
    colorbar.set_label('Phi correlation')
    colorbar.outline.set_visible(False)
    save(fig, 'disease_treatment_heatmap',
         'Numbers show reports with both labels TRUE. Color shows the correlation among records with both labels resolved.\n'
         '* Adjusted q < 0.05 within this comparison family. Gray cells have fewer than 15 observations in at least one margin.')



if __name__ == '__main__':
    rows = e.read(HERE / 'pairwise_results.csv')
    disease_figure({(r['family'], int(r['x_field']), int(r['y_field'])): r for r in rows})
