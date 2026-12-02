import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from decouple import config
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

from src.utils import load_data
from src.variables import prep_variables

REASON_GROUPS = {
    'Barriers':         'barriers_reasons',
    'Refusal':          'refusal_reasons',
    'Low relevance':    'low_perceived_relevance_reasons',
    'Other':            'other_reasons',
}

# How participants can be split: column, levels (lowest to highest) and the
# legend label of each level. 'ses-group' is the Low/High median split of the
# SES index; the others are the three-level SES indicators on their own.
SPLITS = {
    'ses-group': ('ses-group', ['Low', 'High'],
                  ['Low SES', 'High SES']),
    'income':    ('income',    config('income').split(';'),
                  ['Low income', 'Middle income', 'High income']),
    'education': ('education', config('education').split(';'),
                  ['Up to lower secondary', 'High school/vocational', 'University']),
    'SES':       ('SES',       config('SES').split(';'),
                  ['Lower class', 'Middle class', 'Upper class']),
}

# colour and hatch per level: lowest = green, highest = orange (as for the SES
# groups), the middle level of a three-level split gets its own
COLORS  = {'low': "#45BA93", 'high': "#DA672EDB", 'middle': "#4E81D9DB"}
HATCHES = {'low': '//',      'high': '..',        'middle': 'xx'}


def _flag_reasons(df, split_col='ses-group'):
    """
    Return a DataFrame with one column per reason group + the split column.
    """
    sets = {label: {r for r in config(key).split(';')}
            for label, key in REASON_GROUPS.items()}

    def score_group(val, group_set):
        if pd.isna(val):
            return 0
        reasons = {x for x in val.split(',')}
        n = len(reasons & group_set)
        return bool(n) # 1 if person cited ≥1 reason in the group

    out = pd.DataFrame(index=df.index)
    for label, group_set in sets.items():
        out[label] = df['NA-reasons'].apply(score_group, group_set=group_set)

    out[split_col] = df[split_col]

    return out


def _bh_stars(flags, reason_cols):
    """
    Chi-squared test per reason group, with Benjamini-Hochberg FDR correction
    across the groups.
    """
    stars = {}
    p_raw = {}
    for col in reason_cols:
        ct = pd.crosstab(flags['ses-group'], flags[col])
        if ct.shape[1] < 2:
            stars[col] = 'ns'
            continue
        p_raw[col] = chi2_contingency(ct.values)[1]

    # Benjamini-Hochberg FDR over the tests that could be run
    cols = list(p_raw)
    q = dict(zip(cols, multipletests([p_raw[c] for c in cols], method='fdr_bh')[1]))

    print('  [BH-corrected chi-squared]')
    for col in reason_cols:
        if col not in p_raw:
            print(f'    {col[:20]:<22}  (no variation)  ns')
            continue
        s = '***' if q[col] < 0.001 else '**' if q[col] < 0.01 else '*' if q[col] < 0.05 else ''
        stars[col] = s
        print(f'    {col[:20]:<22}  p_raw={p_raw[col]:.4f}  q={q[col]:.4f}  {s}')
    return stars


def plot_na_reasons_type(country: str, output_path: str, split: str = 'ses-group'):

    split_col, groups, legend_labels = SPLITS[split]

    # load the data
    df = load_data(country)
    df = prep_variables(df)

    non_adopters = df[(df['adoption'] == 0) & df[split_col].notna()].copy()

    # shortening label
    non_adopters['NA-reasons'] = non_adopters['NA-reasons'].str.replace(
        "I don't want to use them (e.g., fear of overreliance or reduced skills)", 
        "I don't want to use them", 
    )

    flags = _flag_reasons(non_adopters, split_col)

    reason_cols = [c for c in REASON_GROUPS if c != 'Other'] ## To hide Other:
    group_n = flags.groupby(split_col).size().reindex(groups) # How many respondents in each group
    counts  = flags.groupby(split_col)[reason_cols].sum().reindex(groups) # How many items (respondents) in each reason type

    # percentages
    pct    = counts.div(group_n, axis=0).mul(100)
    ylabel = '% of non adopters'

    n_groups = len(groups)
    x = np.arange(len(reason_cols))
    width = 0.7 / n_groups
    fig, ax = plt.subplots(figsize=(5.5 if n_groups == 2 else 7.5, 5.5))

    # significance stars only for the Low/High SES split; for the three-level
    # splits we just show the percentages
    sig = _bh_stars(flags, reason_cols) if split == 'ses-group' else None

    # role of each level: lowest, highest and (if any) middle
    roles = ['low'] + ['middle'] * (n_groups - 2) + ['high']
    for i, (grp, role, label) in enumerate(zip(groups, roles, legend_labels)):
        bars = ax.bar(x + (i - (n_groups - 1) / 2) * width, pct.loc[grp], width,
                      label=label,
                      color=COLORS[role], alpha=0.90,
                      hatch=HATCHES[role], edgecolor='black', linewidth=0.3)
        ax.bar_label(bars, fmt='%.1f%%', label_type='edge', padding=3,
                     fontsize=12 if n_groups == 2 else 10)

    y_top = pct.values.max()
    if sig is not None:
        for j, col in enumerate(reason_cols):
            ax.text(x[j], pct[col].max() + y_top * 0.06, sig[col],
                    ha='center', va='bottom', fontsize=16, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(reason_cols, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=18)
    ax.tick_params(axis='y', labelsize=14)
    ax.legend(fontsize=14)
    ax.set_ylim(0, max(y_top * 1.15, 10))
    ax.set_axisbelow(True)
    ax.grid(True, axis='y', alpha=0.4)
    ax.grid(False, axis='x')

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f'  Saved → {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Non-adopter user-level reason types (refusal/relevance/barriers) by SES group or SES indicator')
    parser.add_argument('--country', default='all',
                        choices=['all', 'france', 'germany', 'italy',
                                 'netherlands', 'spain', 'uk'])
    parser.add_argument('--split', default='ses-group', choices=list(SPLITS),
                        help="'ses-group' (Low/High SES) or one SES indicator on its own "
                             "(income, education, SES; three levels each)")
    parser.add_argument('--output-dir', default='results/non-adopters')
    args = parser.parse_args()

    split_tag = '' if args.split == 'ses-group' else f'{args.split}_'
    fname = f'na_users_{split_tag}{args.country}.pdf'
    plot_na_reasons_type(args.country, os.path.join(args.output_dir, fname), args.split)
