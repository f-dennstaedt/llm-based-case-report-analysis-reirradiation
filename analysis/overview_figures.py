"""Regenerate the corpus flow, validation, and reporting figures."""
from reproduce import DATA, OUT, read_csv
import json

FIGURES = OUT
FIELDS = read_csv(DATA / "field_dictionary.csv")
FULL = json.loads((OUT / "results.json").read_text())
AUDIT = FULL
VALID = {int(r["field"]): r for r in read_csv(OUT / "binary_per_field.csv")}
CORPUS = {int(r["field"]): r for r in read_csv(OUT / "hybrid_descriptive.csv")}
SELECTED = FULL["flow_hybrid"]["reirradiation"]
LABELS = [
    'Single human patient', 'Radiotherapy received', 'Multiple independent courses',
    'Same-region retreatment', 'Age', 'Male sex mentioned', 'Female sex mentioned',
    'More than two same-region courses', 'Same disease indication', 'In-field recurrence',
    'Pain indication', 'Second independent disease', 'Malignant indication', 'Benign indication',
    'Lymphoma', 'Head and neck cancer', 'Breast cancer', 'Prostate cancer', 'Lung cancer',
    'Cervical cancer', 'Brain tumor', 'Gastrointestinal cancer', 'Photon RT', 'Proton RT',
    'Brachytherapy', 'Electron RT', 'Kilovoltage photon RT', 'VMAT or IMRT', 'Stereotactic RT',
    'Lattice RT', 'First total dose reported', 'First total dose value', 'First fraction dose reported',
    'First fraction dose value', 'Second fraction dose reported', 'Second fraction dose value',
    'Combined surgery', 'Combined chemotherapy', 'Combined immunotherapy', 'Combined hyperthermia',
    'Side effects', 'Improved tumor control', 'Necrosis', 'Carotid blowout', 'Central neuropathy',
    'Spinal cord neuropathy', 'Interval reported', 'Interval value', 'Death mentioned',
    'Second total dose reported', 'Second total dose value', 'Bladder cancer', 'Sarcoma',
    'Metastasis', 'Liver cancer', 'Fistula', 'Fibrosis', 'Symptom relief', 'Organ preservation',
    'Carbon ion RT', 'Boron neutron capture therapy',
]
assert len(LABELS) == len(FIELDS)
FIGURE_NAMES = {
    1: 'figure_1_corpus_flow',
    2: 'figure_2_validation_performance',
    3: 'figure_3_corpus_reporting',
}


def label(q):
    return LABELS[q - 1]


def percent(value, digits=1):
    return f'{float(value) * 100:.{digits}f}' if value not in ('', None) else 'NE'


def number(value):
    return f'{float(value):.3f}' if value not in ('', None) else 'NE'


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    teal, blue, ink, muted, grid = '#147a72', '#375c81', '#1c3043', '#4d6071', '#dce5eb'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': ink,
                         'axes.labelcolor': ink, 'xtick.color': muted, 'ytick.color': ink,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.edgecolor': grid, 'svg.fonttype': 'none'})
    FIGURES.mkdir(exist_ok=True)

    def save(fig, index):
        for suffix in ('.png', '.svg'):
            fig.savefig(FIGURES / (FIGURE_NAMES[index] + suffix), dpi=260, facecolor='white')
        plt.close(fig)

    def panel_title(fig, title, sub):
        fig.text(.04, .94, title, fontsize=19, weight='bold', va='top')
        fig.text(.04, .865, sub, fontsize=10.5, color=muted, va='top')

    def arrow(ax, start, end):
        ax.annotate('', xy=end, xytext=start, arrowprops={'arrowstyle': '->', 'color': muted, 'lw': 1.3})

    def box(ax, x, y, text, color, background):
        ax.text(x, y, text, ha='center', va='center', weight='bold', linespacing=1.45, color=color,
                bbox={'boxstyle': 'round,pad=.7', 'facecolor': background, 'edgecolor': color})

    fig = plt.figure(figsize=(10, 6))
    panel_title(fig, 'Formation of the descriptive corpus', 'Eligibility required TRUE on all four screening questions.')
    ax = fig.add_axes([.05, .06, .9, .76])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    box(ax, .5, .89, f"{FULL['n_extraction']:,} title-and-abstract records", ink, '#f1f5f8')
    box(ax, .24, .59, '100 records with adjudication\nConsensus used for all fields', teal, '#e6f5f3')
    box(ax, .76, .59, '5,628 records without adjudication\nDeepInfra predictions used', blue, '#edf3fa')
    box(ax, .24, .32, f"{AUDIT['source_counts']['Adjudicated reference']} eligible by consensus", teal, '#e6f5f3')
    box(ax, .76, .32, f"{AUDIT['source_counts']['DeepInfra']} eligible by model selection", blue, '#edf3fa')
    box(ax, .5, .08, f'{SELECTED} eligible reports in the combined corpus', ink, '#f1f5f8')
    for x in (.24, .76):
        arrow(ax, (.5, .82), (x, .69))
        arrow(ax, (x, .49), (x, .395))
        arrow(ax, (x, .255), (.5, .145))
    save(fig, 1)

    selected = [1, 2, 3, 4, 7, 8, 10, 23, 25, 37, 41, 42, 47, 58, 59]
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.5), sharey=True)
    fig.subplots_adjust(left=.35, right=.97, top=.79, bottom=.09, wspace=.19)
    panel_title(fig, 'Boolean coverage and performance', 'Predictions from the full DeepInfra run evaluated on the 100 adjudicated abstracts.')
    for ax, (metric, title, color) in zip(axes, [
        ('response_coverage', 'Prediction coverage', blue), ('f1_complete', 'F1 among predictions', teal)
    ]):
        y = list(range(len(selected)))
        values = [float(VALID[q][metric]) * 100 for q in selected]
        ax.barh(y, values, color=color, height=.57)
        for i, (q, v) in enumerate(zip(selected, values)):
            info = f"{VALID[q]['covered']}/{VALID[q]['n']}" if metric == 'response_coverage' else f'{v:.0f}%'
            ax.text(v + 2, i, info, va='center', color=ink, fontsize=8.4)
        ax.set_yticks(y, [f'Q{q}  {label(q)}' for q in selected])
        ax.set_title(title, fontsize=12, weight='bold', loc='left')
        ax.set_xlim(0, 128)
        ax.set_xticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(y) - .55, -.55)
        ax.grid(axis='x', color=grid, linewidth=.7)
        ax.set_axisbelow(True)
    save(fig, 2)

    selected = [42, 41, 59, 49, 58, 47, 50, 31, 35, 33]
    fig, ax = plt.subplots(figsize=(10, 6.4))
    fig.subplots_adjust(left=.30, right=.95, top=.79, bottom=.15)
    panel_title(fig, 'Outcome and treatment reporting in eligible abstracts',
                f'Positive labels among the {SELECTED} reports in the combined corpus.')
    y = list(range(len(selected)))
    values = [float(CORPUS[q]['true_percent_corpus']) for q in selected]
    ax.barh(y, values, color=[teal] * 5 + [blue] * 5, height=.62)
    for i, (q, v) in enumerate(zip(selected, values)):
        ax.text(v + .85, i, f"{CORPUS[q]['true']} ({v:.1f}%)", va='center', fontsize=10)
    ax.set_yticks(y, [label(q) for q in selected])
    ax.set_ylim(len(y) - .4, -.65)
    ax.set_xlim(0, 59)
    ax.set_xlabel('Share of all eligible reports')
    ax.set_xticks(range(0, 56, 10), [f'{x}%' for x in range(0, 56, 10)])
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=grid, linewidth=.7)
    ax.set_axisbelow(True)
    save(fig, 3)



if __name__ == "__main__":
    figures()
