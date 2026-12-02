import os
import argparse
import pandas as pd
import numpy as np
import seaborn as sns
from decouple import config
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests

from src.utils import load_data
from src.variables import prep_variables

# False Discovery Rate
FDR_ALPHA = 0.05


# ── target panels (column, model_type, display_label) ────────────────────────

TARGETS = [
    ('adoption',          'logit',   'AI Adoption',         'orange'),
    # ('ai-group',          'logit',   'AI engagement',       'orange'),
    # ('ai-group-adopters', 'logit',   'AI engagement',       'blue'),
    # ('freq',              'logit',   'Frequency',           'blue'),
    ('freqJ',             'ordinal', 'Freq. Job',       'blue'),
    ('freqP',             'ordinal', 'Freq. Personal',  'blue'),
    # ('PU',                'logit',   'Usefulness',          'blue'),
    ('PUJ',               'ordinal', 'Usefulness Job',      'blue'),
    ('PUP',               'ordinal', 'Usefulness Personal', 'blue'),
    # ('SA',                'ordinal', 'Satisfaction',        'blue'),
    ('PE',                'ordinal', 'Enjoyment',           'blue'),
    ('PEU',               'ordinal', 'Ease of Use',         'blue'),
    # ('IQ',                'ordinal', 'Info Quality',        'blue'),
]

# ── plot config ───────────────────────────────────────────────────────────────

_VAR_LABELS = {
    'SES':       'Self-perceived',
    'income':    'Income',
    'education': 'Edu.',
}

BASELINES = {
    'income':    'Middle',
    'gender':    'Non-Woman',
    'age':       '45-59',
    'country':   'uk',
    'education': 'High school, vocational',
    'subject':   'Generic/Other',
    'community': 'Suburban',
    'SES':       'Middle class',
    'DL-index':  'medium',
    'PL-1':      'ambivalent',
    'PL-2':      'ambivalent',
}

_SES_SHADE = {
    'SES_Upper class':                  'high',
    'SES_Lower class':                  'low',
    'income_High':                      'high',
    'income_Low':                       'low',
    'education_University':             'high',
    'education_Up to lower secondary':  'low',
}

# rows of the results table: (key in the coefficient table, label, SES indicator)
TABLE_ROWS = [
    ('education_Up to lower secondary', 'Education: up to lower secondary', 'education'),
    ('education_University',            'Education: university',            'education'),
    ('income_Low',                      'Income: low',                      'income'),
    ('income_High',                     'Income: high',                     'income'),
    ('SES_Lower class',                 'Social class: lower',              'SES'),
    ('SES_Upper class',                 'Social class: upper',              'SES'),
]

_ORANGE = {'high': '#8B3A00', 'low': '#D46F03', 'mid': '#F5C48A'}
_BLUE   = {'high': '#0D3B6E', 'low': "#4681B8", 'mid': '#90C4E8'}


# ── helpers ───────────────────────────────────────────────────────────────────

def fit_logit(X_sm, y):
    try:
        return sm.Logit(y, X_sm).fit(disp=False)
    except Exception as e:
        print(f"  Logit failed: {e}")
        return None


def fit_ordinal(X, y):
    try:
        return OrderedModel(y, X, distr='logit').fit(method='bfgs', disp=False)
    except Exception as e:
        print(f"  Ordinal failed: {e}")
        return None


def results_df(model, model_type):
    df = pd.DataFrame({
        'value': model.params,
        'err':   model.bse * 1.96,
        'p':     model.pvalues,
    })
    if model_type == 'logit':
        return df.drop(index='const')
    threshold_labels = [c for c in df.index if '/' in c]
    return df.drop(index=threshold_labels)


def _mask_separated(res, X, y, label):
    """
    Complete separation: if every respondent with a dummy equal to 1 falls in the
    same extreme category of the outcome, the maximum-likelihood coefficient does
    not exist (it diverges to +/-inf, with a meaningless SE of hundreds). Such
    coefficients are set to NaN ('not estimable'): they are left out of the plot
    and of the BH correction, and reported as 'n.e.' in the table.
    """
    for idx in res.index:
        if idx not in X.columns:
            continue
        group_y = y[X[idx] == 1]
        if len(group_y) and group_y.nunique() == 1 and group_y.iloc[0] in (y.min(), y.max()):
            print(f"  {label}: '{idx}' not estimable (complete separation: all "
                  f"{len(group_y)} respondents in one outcome category)")
            res.loc[idx, ['value', 'err', 'p']] = np.nan
    return res


def _adjust_pvalues(panels):
    """
    Benjamini-Hochberg FDR over the SES coefficients, in two separate families:
    adoption (full sample) and engagement (all outcomes modelled on adopters).
    Adds a column 'q' to every panel's results.
    """
    for family in ('adoption', 'engagement'):
        members = [res for res, _, _, fam, _ in panels if fam == family]
        if not members:
            continue
        p = pd.concat([res['p'] for res in members]).dropna()
        q = pd.Series(multipletests(p.values, alpha=FDR_ALPHA, method='fdr_bh')[1])
        offset = 0
        for res in members:
            n = int(res['p'].notna().sum())
            res['q'] = np.nan
            res.loc[res['p'].notna(), 'q'] = q.values[offset:offset + n]
            offset += n

        n_raw = int(sum((res['p'] < FDR_ALPHA).sum() for res in members))
        n_adj = int(sum((res['q'] < FDR_ALPHA).sum() for res in members))
        print(f"  BH-FDR over {len(p)} {family} coefficients: "
              f"{n_adj} significant at q<{FDR_ALPHA}, was {n_raw} unadjusted")


def _nice_label(dummy_name):
    parts = dummy_name.split('_', 1)
    if len(parts) == 2:
        var, cat = parts
        label = f"{_VAR_LABELS.get(var, var)}: {cat}"
        shade = _SES_SHADE.get(dummy_name)
        if shade == 'high':
            label += ' (↑)'
        elif shade == 'low':
            label += ' (↓)'
        return label
    return dummy_name


def _draw_forest(ax, res_df, palette, title, show_yticks, fixed_axis=True):
    y_arr = np.arange(len(res_df))
    for i, (idx, row) in enumerate(res_df.iterrows()):
        c = palette[_SES_SHADE.get(idx, 'mid')]
        if pd.isna(row['value']):      # not estimable (complete separation)
            ax.text(0, y_arr[i], 'n.e.', ha='center', va='center', fontsize=14,
                    style='italic', color=c, zorder=3)
            continue
        ax.errorbar(row['value'], y_arr[i], xerr=row['err'],
                    fmt='none', ecolor=c, capsize=0, elinewidth=2, zorder=2)
        # significance is read off the BH-adjusted q, not the raw p
        if row['q'] < FDR_ALPHA:
            ax.scatter(row['value'], y_arr[i], facecolors=c, edgecolors=c,
                       s=150, zorder=3)
        else:
            ax.scatter(row['value'], y_arr[i], facecolors='#ffffff', edgecolors=c,
                       s=150, zorder=3, linewidths=1.5)
    ax.axvline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.8, zorder=1)
    if fixed_axis:
        # pooled plots: same ticks and guide lines (-1 ... 1) in every panel
        for x in (-1, -0.5, 0.5, 1):
            ax.axvline(x, color='grey', linestyle='--', linewidth=0.6, alpha=0.4, zorder=1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xticklabels(['-1', '-0.5', '0', '0.5', '1'], fontsize=18)
    else:
        # country plots: the intervals are wider and differ between panels, so the
        # axis is left to adapt to each panel, with only a few ticks
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=3))
        ax.tick_params(axis='x', labelsize=16)
        ax.grid(True, axis='x', linestyle='--', linewidth=0.6, alpha=0.4)
    ax.set_title(title, fontweight='bold', pad=12, fontsize=20)
    if fixed_axis:
        ax.grid(False, axis='x')
    ax.grid(False, axis='y')
    ax.set_yticks(y_arr)
    ax.set_yticklabels([_nice_label(n) for n in res_df.index], fontsize=17)
    if not show_yticks:
        ax.tick_params(labelleft=False)
    sns.despine(ax=ax, left=not show_yticks)


def _draw_header(fig, axes, text, color, fontsize=17):
    """
    Thin bracket spanning `axes` with `text` above it, placed above the panel
    titles. Drawn in figure coordinates, so call it after tight_layout().
    """
    x0 = min(ax.get_position().x0 for ax in axes)
    x1 = max(ax.get_position().x1 for ax in axes)
    # panel title (20 pt + 12 pt pad) plus a small gap, as a fraction of the figure height
    y = axes[0].get_position().y1 + (12 + 20 * 1.35 + 6) / (fig.get_figheight() * 72)
    tick = 5 / (fig.get_figheight() * 72)

    fig.add_artist(Line2D([x0, x0, x1, x1], [y - tick, y, y, y - tick],
                          transform=fig.transFigure, color=color, linewidth=1.5))
    fig.text((x0 + x1) / 2, y + tick * 0.6, text, ha='center', va='bottom',
             color=color, fontsize=fontsize, fontweight='bold')


def _save_table(panels, table_info, features_mode, country):
    """
    Results table behind the forest plot, as a CSV: one block of rows per
    outcome (the outcome is named in the first row of its block only), one row
    per SES category, with the mean of the outcome in the category's reference
    group (unadjusted), the coefficient, its SE and 95% CI, the raw p and the
    BH-adjusted q. Reference categories get no row of their own.
    """
    # '-0.00' would otherwise be printed for tiny negative values
    num = lambda x: '' if pd.isna(x) else f"{x:.2f}".replace('-0.00', '0.00')
    pv  = lambda x: '' if pd.isna(x) else ('<0.001' if x < 0.001 else f"{x:.3f}")

    rows = []
    for (res, _, _, _, _), info in zip(panels, table_info):
        res = res.reindex([key for key, _, _ in TABLE_ROWS])
        for i, (key, label, feat) in enumerate(TABLE_ROWS):
            r = res.loc[key]
            not_est = pd.isna(r['value'])
            outcome = (f"{info['label']} ({info['model_type']}, N = {info['n']:,})"
                       if i == 0 else '')
            rows.append({
                'Outcome':   outcome,
                'Predictor': label,
                'Ref. mean': num(info['ref_means'][feat]),
                'β':         'n.e.' if not_est else num(r['value']),
                'SE':        '' if not_est else num(r['err'] / 1.96),
                '95% CI':    '' if not_est else f"[{num(r['value'] - r['err'])}, {num(r['value'] + r['err'])}]",
                'p':         pv(r['p']),
                'q':         pv(r['q']),
            })

    file_name = f'regression-table_{features_mode}{"" if country == "all" else f"-{country}"}.csv'
    save_path = os.path.join('results/regression', file_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pd.DataFrame(rows).to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"Saved → {save_path}")


def _fmt_n(values):
    values = sorted(set(values))
    return f"{values[0]:,}" if len(values) == 1 else f"{values[0]:,}–{values[-1]:,}"


# ── main ──────────────────────────────────────────────────────────────────────

def run_regressions(country, features_mode):

    # load and prepare the data
    df = load_data(country)
    df = prep_variables(df)

    # set up the features for the regression
    features_key = 'SES_FEATURES' if features_mode == 'ses' else 'DEMOGRAPHIC_FEATURES'
    features = config(features_key).split(';')

    # prepare the baselines
    if 'subject' in features:
        merge_vals = [
            'Generic programmes and qualifications (general education without a specific subject focus)',
            'Other field:',
        ]
        df['subject'] = df['subject'].astype(object).replace(
            {v: 'Generic/Other' for v in merge_vals}
        )
    cols_to_drop_base = [f'{v}_{c}' for v, c in BASELINES.items()]

    ses_prefixes = tuple(f'{f}_' for f in config('SES_FEATURES').split(';')) ###

    panels = []   # list of (res_df, palette, label, fdr_family, n_obs)
    table_info = []   # for the results table, one dict per panel
    ref_order = None # keep track of the order of the variables (y-ax)

    for col, model_type, label, color_scheme in TARGETS:

        print(f"\nFitting {label} ({col})...")

        df_model = df[features + [col]].dropna()

        # prepare the target variable
        if model_type == 'ordinal':
            codes = df_model[col].cat.codes
            df_model = df_model[codes >= 0]
            y = df_model[col].cat.codes
        else:
            if hasattr(df_model[col], 'cat'):
                codes = df_model[col].cat.codes
                df_model = df_model[codes >= 0]
                y = df_model[col].cat.codes.astype(float)
            else:
                y = df_model[col]

        # get dummies of the features for the regression
        X_raw = pd.get_dummies(df_model[features], drop_first=False).astype(float)

        # drop (specific) baseline values (i.e., middle values)
        drop_cols = [c for c in cols_to_drop_base if c in X_raw.columns]
        X_raw = X_raw.drop(columns=drop_cols)

        # check if after dropping the baseline there are any column 
        # with constant value, and drop them
        constant_cols = X_raw.columns[X_raw.nunique() <= 1].tolist()
        if constant_cols:
            print(f"  Dropping constant columns: {constant_cols}")
            X_raw = X_raw.drop(columns=constant_cols)

        # fit the logit/ordinal model
        if model_type == 'logit':
            # logit model require a constant
            model = fit_logit(sm.add_constant(X_raw), y)
        else:
            model = fit_ordinal(X_raw, y)

        if model is None:
            continue

        res = results_df(model, model_type)

        # keep only SES_FEATURES rows for the plot
        res = res.loc[[idx for idx in res.index
                       if any(idx.startswith(p) for p in ses_prefixes)]]

        res = _mask_separated(res, X_raw, y, label)

        # set variables order (y-ax) based on first regression
        if ref_order is None:
            res = res.sort_values('value')
            ref_order = res.index
        else:
            res = res.reindex(ref_order)

        palette = _ORANGE if color_scheme == 'orange' else _BLUE

        # store (1) regression resuls (only SES, already 
        # ordered according to ref_order, ie first regression);
        # (2) colore palette to use; (3) name of target variable;
        # (4) FDR family the outcome belongs to; (5) number of respondents in the model
        family = 'adoption' if col == 'adoption' else 'engagement'
        panels.append((res, palette, label, family, len(y)))

        # unadjusted mean of the outcome in the reference group of each SES indicator
        ref_means = {f: y[df_model[f] == BASELINES[f]].mean()
                     for f in config('SES_FEATURES').split(';')}
        table_info.append({'label': label, 'n': len(y), 'ref_means': ref_means,
                           'model_type': 'logit' if model_type == 'logit' else 'ordered logit'})

    _adjust_pvalues(panels)
    _save_table(panels, table_info, features_mode, country)

    # ── plot ──────────────────────────────────────────────────────────────────
    n = len(panels)
    sns.set_context("talk")
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(1, n, sharey=True, figsize=(n * 3, 3.5))

    for i, (res, palette, label, _, _) in enumerate(panels):
        # i == 0: only show yticks for the firsr regression
        _draw_forest(axes[i], res, palette, label, show_yticks=(i == 0),
                     fixed_axis=(country == 'all'))

    fig.tight_layout()

    # spanning headers: adoption (first panel) and engagement (all other panels);
    # N is the number of respondents actually used in the fitted models
    adoption_n   = [n_obs for _, _, _, fam, n_obs in panels if fam == 'adoption']
    engagement_n = [n_obs for _, _, _, fam, n_obs in panels if fam == 'engagement']
    is_adoption  = [fam == 'adoption' for _, _, _, fam, _ in panels]
    if adoption_n:
        _draw_header(fig, [ax for ax, a in zip(axes, is_adoption) if a],
                    f"AI adoption", _ORANGE['high'])
    if engagement_n:
        _draw_header(fig, [ax for ax, a in zip(axes, is_adoption) if not a],
                     f"AI engagement (adopters only)", _BLUE['high'])

    file_name = f'regression-features_{features_mode}{"" if country == "all" else f"-{country}"}.pdf'
    save_path = os.path.join('results/regression', file_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved → {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--country", 
                        choices=['all','uk','france','germany','netherlands','italy','spain'], 
                        default='all',
                        help="Country name or 'all'")
    parser.add_argument("--features", 
                        choices=['ses', 'all'], 
                        default='ses',
                        help="regression fits on SES_FEATURES only or on DEMOGRAPHIC_FEATURES")
    args = parser.parse_args()
    run_regressions(args.country, args.features)
