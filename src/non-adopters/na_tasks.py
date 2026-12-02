import os
import argparse
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests

from src.utils import load_data
from src.variables import prep_variables

# Task names as in the survey (without the "(eg, ...)" examples), in the order
# of the columns <question>_1 ... <question>_8. Column _9 of NA-2 is the
# attention check and is ignored.
TASKS = [
    'Technology navigation and online administration',
    'Obtain and understand information',
    'Creative tasks',
    'Writing tasks and reading',
    'Collaboration, communication, or coordination with others',
    'Care and support for others',
    'Learning',
    'Physical labor',
]

QUESTIONS = {
    'NA-2': {
        'title':   'How often have you encountered the following tasks in your daily life in the past three months?',
        'options': ['Never or rarely', 'Sometimes', 'Daily or very often'],
    },
    'NA-3': {
        'title':   'How likely would you use an AI tool to help you with the following tasks?',
        'options': ['Unlikely', 'Neither likely nor unlikely', 'Likely'],
    },
}

OPTION_COLORS = ['#C6DBEF', '#6BAED6', '#08519C']   # light -> dark, in option order
SES_COLORS    = {'Low': '#45BA93', 'High': '#DA672E'}   # same colours, opacity and
SES_HATCHES   = {'Low': '//', 'High': '..'}             # hatching as na_users.py
BAR_ALPHA     = 0.90
BAR_H         = 0.26                                # height of one option bar
OFFSETS       = (-1, 0, 1)                          # option bars within a task


def _response_pct(non_adopters, question, options):
    """% of non-adopters choosing each option, per task (rows sum to 100)."""
    rows = {}
    for i, task in enumerate(TASKS, start=1):
        answers = non_adopters[f'{question}_{i}'].dropna()
        rows[task] = answers.value_counts().reindex(options, fill_value=0) / len(answers) * 100
    return pd.DataFrame(rows).T


def _ses_pct(non_adopters, question, options):
    """% of Low / High SES among those who chose each option, per task.
    Returns a dict {group: DataFrame(tasks x options)}; Low + High = 100."""
    low = pd.DataFrame(index=TASKS, columns=options, dtype=float)
    for i, task in enumerate(TASKS, start=1):
        col = non_adopters[f'{question}_{i}']
        for opt in options:
            sub = non_adopters.loc[col == opt, 'ses-group']
            if len(sub):
                low.loc[task, opt] = 100 * (sub == 'Low').mean()
    return {'Low': low, 'High': 100 - low}


def _task_stars(non_adopters, question, options):
    """
    Chi-squared test of independence between SES group (Low/High) and the
    response, one test per task, with Benjamini-Hochberg FDR correction over
    the tasks. Returns {task: stars} ('' when q >= 0.05).
    """
    p_raw = []
    for i in range(1, len(TASKS) + 1):
        ct = pd.crosstab(non_adopters['ses-group'], non_adopters[f'{question}_{i}'])
        ct = ct.reindex(columns=options, fill_value=0)
        ct = ct.loc[:, ct.sum() > 0]
        p_raw.append(chi2_contingency(ct.values)[1] if ct.shape[1] > 1 else 1.0)

    q = multipletests(p_raw, method='fdr_bh')[1]

    print(f'  [{question}: BH-corrected chi-squared, SES x response, per task]')
    stars = {}
    for task, p, qi in zip(TASKS, p_raw, q):
        s = '***' if qi < 0.001 else '**' if qi < 0.01 else '*' if qi < 0.05 else ''
        stars[task] = s
        print(f'    {task[:40]:<42}  p_raw={p:.4f}  q={qi:.4f}  {s}')
    return stars


def plot_na_tasks(country: str, question: str, output_dir: str):

    # load the data
    df = load_data(country)
    df = prep_variables(df)
    non_adopters = df[(df['adoption'] == 0) & df['ses-group'].notna()].copy()

    options = QUESTIONS[question]['options']
    pct     = _response_pct(non_adopters, question, options)
    ses     = _ses_pct(non_adopters, question, options)
    print(f"  {question}: {len(non_adopters)} non-adopters")
    stars   = _task_stars(non_adopters, question, options)

    y_task = np.arange(len(TASKS))
    labels = [textwrap.fill(t, 26) for t in TASKS]

    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(15, 11))

    # ── left: % of non-adopters per option, per task ──────────────────────────
    for k, opt in enumerate(options):
        y = y_task + OFFSETS[k] * (BAR_H + 0.02)
        bars = ax1.barh(y, pct[opt].values, BAR_H, label=opt,
                        color=OPTION_COLORS[k], alpha=BAR_ALPHA,
                        edgecolor='black', linewidth=0.3)
        ax1.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=11)

    # axis only as long as the longest bar plus room for its label
    ax1.set_xlim(0, np.ceil((pct.values.max() + 10) / 10) * 10)
    ax1.set_xlabel('% of non-adopters', fontsize=16)
    ax1.legend(fontsize=13, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3,
               frameon=False)

    # ── right: SES composition of each option, per task ───────────────────────
    for k, opt in enumerate(options):
        y   = y_task + OFFSETS[k] * (BAR_H + 0.02)
        low = ses['Low'][opt].values
        high = ses['High'][opt].values
        ax2.barh(y, low, BAR_H, color=SES_COLORS['Low'], alpha=BAR_ALPHA,
                 hatch=SES_HATCHES['Low'], edgecolor='black', linewidth=0.3,
                 label='Low SES' if k == 0 else None)
        ax2.barh(y, high, BAR_H, left=low, color=SES_COLORS['High'], alpha=BAR_ALPHA,
                 hatch=SES_HATCHES['High'], edgecolor='black', linewidth=0.3,
                 label='High SES' if k == 0 else None)
        for yi, l, h in zip(y, low, high):
            if np.isnan(l):
                continue
            # white box behind the numbers so they stay readable over the hatching
            for xi, v in ((l / 2, l), (l + h / 2, h)):
                ax2.text(xi, yi, f'{v:.0f}%', ha='center', va='center', fontsize=11,
                         bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.8))

    # Reference: SES split of all non-adopters. A bar boundary to the right of
    # the line means Low SES is over-represented among those choosing the option.
    low_share = 100 * (non_adopters['ses-group'] == 'Low').mean()
    ax2.axvline(low_share, color='black', linestyle='--', linewidth=1.6, zorder=5,
                label=f'Overall split ({low_share:.0f}/{100 - low_share:.0f})')

    # significance of SES x response, one marker per task at the right edge
    for yi, task in zip(y_task, TASKS):
        ax2.text(1.012, yi, stars[task], transform=ax2.get_yaxis_transform(),
                 ha='left', va='center', fontsize=20, fontweight='bold')
    # ax2.text(1.0, -0.17, '* q < 0.05   ** q < 0.01   *** q < 0.001  (χ² per task, BH-corrected)',
            #  transform=ax2.transAxes, ha='right', va='top', fontsize=13)

    ax2.set_xlim(0, 100)
    ax2.set_xlabel('% of respondents choosing the option', fontsize=16)
    ax2.legend(fontsize=13, loc='upper center', bbox_to_anchor=(0.5, -0.09), ncol=3,
               frameon=False)

    # ── shared y axis: tasks, first task on top; option bars in option order ──
    ax1.set_yticks(y_task)
    ax1.set_yticklabels(labels, fontsize=14)
    ax1.set_ylim(len(TASKS) - 0.5, -0.5)
    for ax in (ax1, ax2):
        ax.tick_params(axis='x', labelsize=13)
        ax.set_axisbelow(True)
        ax.grid(True, axis='x', alpha=0.4)
        ax.grid(False, axis='y')
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    fig.suptitle(QUESTIONS[question]['title'], fontsize=21, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.98))   # leave white space under the title

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f'na_tasks_{question}_{country}.pdf')
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f'  Saved → {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Non-adopters: task exposure (NA-2) and willingness to use AI (NA-3), overall and by SES')
    parser.add_argument('--country', default='all',
                        choices=['all', 'france', 'germany', 'italy',
                                 'netherlands', 'spain', 'uk'])
    parser.add_argument('--output-dir', default='results/non-adopters')
    args = parser.parse_args()

    for question in QUESTIONS:
        plot_na_tasks(args.country, question, args.output_dir)
