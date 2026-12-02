import os
import argparse
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from decouple import config
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.utils import load_data
from src.variables import prep_variables


# ── registry ──────────────────────────────────────────────────────────────────

TARGET_LABELS = {
    'adoption':  'AI Adoption',
    'PE':        'Enjoyment',
    'PUJ':       'Usefulness Job',
    'PUP':       'Usefulness Personal',
    'PEU':       'Ease of Use',
    'freqJ':     'Frequency Job',
    'freqP':     'Frequency Personal',
}

BASELINES = {
    'community': 'Suburban',
    'gender':    'Non-Woman',
    'age':       '45-59',
    'country':   'uk',
    'subject':   'Generic/Other',
    'DL-index':  'medium',
    'PL-1':      'ambivalent',
    'PL-2':      'ambivalent',
}

COLOR   = {'full sample': '#8B3A00', 'adopters': '#0D3B6E'}

# False Discovery Rate
FDR_ALPHA = 0.05


# ── data preparation ──────────────────────────────────────────────────────────

def _encode_covariates(df, features):
    df_m = df.copy()
    if 'subject' in features:
        merge_vals = [
            'Generic programmes and qualifications (general education without a specific subject focus)',
            'Other field:',
        ]
        df_m['subject'] = df_m['subject'].astype(object).replace(
            {v: 'Generic/Other' for v in merge_vals}
        )
    X = pd.get_dummies(df_m[features], drop_first=False).astype(float)

    # One level per categorical has to go, otherwise the dummies are collinear.
    drop_cols = []
    for v in features:
        baseline = f'{v}_{BASELINES.get(v)}'
        drop_cols.append(baseline)
    X = X.drop(columns=drop_cols)
    const_cols = X.columns[X.nunique() <= 1].tolist()
    if const_cols:
        print(f"    Dropping constant columns: {const_cols}")
        X = X.drop(columns=const_cols)
    return X


def _prepare_targets(df):
    """Return {target: numeric numpy array} aligned with df's integer index."""
    df_t = df.copy()
    out = {}
    for t in TARGET_LABELS:
        col = df_t[t]
        if hasattr(col, 'cat'):
            codes = col.cat.codes.astype(float)
            codes[codes < 0] = np.nan   # cat.codes uses -1 for NaN
            out[t] = codes.values
        else:
            out[t] = col.astype(float).values
    return out


# ── propensity score and matching ─────────────────────────────────────────────

def _fit_propensity(X, treatment):
    lr = LogisticRegression(C=np.inf, max_iter=1000)
    lr.fit(X, treatment)
    return lr.predict_proba(X)[:, 1]


def _match_1to1(ps, treatment, caliper_sd_factor=0.2):
    """
    Greedy 1:1 nearest-neighbour matching without replacement, performed on the
    logit of the propensity score. Caliper = caliper_sd_factor × std(logit(ps)).
    """
    ps_clip  = np.clip(ps, 1e-6, 1 - 1e-6)
    logit_ps = np.log(ps_clip / (1 - ps_clip))
    caliper  = caliper_sd_factor * logit_ps.std()

    treated_idx = np.where(treatment == 1)[0]
    control_idx = np.where(treatment == 0)[0]

    nn = NearestNeighbors(n_neighbors=len(control_idx), algorithm='ball_tree')
    nn.fit(logit_ps[control_idx].reshape(-1, 1))
    distances, local_indices = nn.kneighbors(logit_ps[treated_idx].reshape(-1, 1))

    # Flatten (distance, treated_i, control_local_i) candidates within caliper;
    # kneighbors returns each row sorted ascending, so we can break out early.
    candidates = []
    for i in range(len(treated_idx)):
        for rank in range(len(control_idx)):
            dist = distances[i, rank]
            if dist > caliper:
                break
            candidates.append((dist, i, local_indices[i, rank]))
    candidates.sort(key=lambda c: c[0])

    # Process best matches first to minimise total distance, falling back to
    # the next-closest control when a treated unit's top choice is taken.
    matched_treated, matched_control = [], []
    used_treated, used_controls = set(), set()
    for dist, i, ctrl_local in candidates:
        if i in used_treated or ctrl_local in used_controls:
            continue
        matched_treated.append(treated_idx[i])
        matched_control.append(control_idx[ctrl_local])
        used_treated.add(i)
        used_controls.add(ctrl_local)

    return np.array(matched_treated), np.array(matched_control)


def _common_support(ps, treatment):
    """
    Min–max (Dehejia–Wahba) common support: the propensity-score interval in
    which both SES groups are represented. Units outside it have no comparable
    counterpart at any distance.
    """
    ps_t, ps_c = ps[treatment == 1], ps[treatment == 0]
    lo = max(ps_t.min(), ps_c.min())
    hi = min(ps_t.max(), ps_c.max())

    on_support  = (ps >= lo) & (ps <= hi)
    off_treated = ~on_support & (treatment == 1)
    n_treated   = max(int((treatment == 1).sum()), 1)

    return {
        'lo':              lo,
        'hi':              hi,
        'n_off':           int((~on_support).sum()),
        'pct_off':         100 * float((~on_support).mean()),
        'n_off_treated':   int(off_treated.sum()),
        'pct_off_treated': 100 * float(off_treated.sum()) / n_treated,
    }


def _run_matching(df_clean, treatment, features, pos):
    """
    Fit the propensity score and match 1:1 using only the rows in `pos`
    (positional indices into df_clean). The score is re-estimated on that
    subsample: P(High SES | X) fitted on everyone is not the balancing score
    inside the adopter stratum.

    Returns the balance table plus matched indices mapped back to df_clean
    positions, so they can index the full-sample target arrays. The fitted
    score and its treatment vector come back too, for the common-support check.
    """
    t_sub = treatment[pos]
    X     = _encode_covariates(df_clean.iloc[pos], features)

    ps = _fit_propensity(X.values, t_sub)
    print(f"   Propensity score range: [{ps.min():.3f}, {ps.max():.3f}]")

    local_treated, local_control = _match_1to1(ps, t_sub)
    balance_df = _balance_table(X, t_sub, local_treated, local_control)

    return (balance_df, pos[local_treated], pos[local_control],
            int(t_sub.sum()), ps, t_sub)


# ── balance table ─────────────────────────────────────────────────────────────

def _pooled_sd(x_t, x_c):
    return np.sqrt((x_t.var() + x_c.var()) / 2)


def _smd(x_t, x_c, pooled_sd):
    return np.nan if pooled_sd == 0 else (x_t.mean() - x_c.mean()) / pooled_sd


def _balance_table(X, treatment, m_treated, m_control):
    rows = []
    for col in X.columns:
        x = X[col].values
        # Austin (2009): the denominator stays the pre-matching pooled SD for
        # both columns, so before/after differences reflect the means moving
        # closer and not the variance shrinking in the matched subsample.
        sd = _pooled_sd(x[treatment == 1], x[treatment == 0])
        rows.append({
            'covariate':        col,
            'mean_high_before': x[treatment == 1].mean(),
            'mean_low_before':  x[treatment == 0].mean(),
            'smd_before':       _smd(x[treatment == 1], x[treatment == 0], sd),
            'mean_high_after':  x[m_treated].mean(),
            'mean_low_after':   x[m_control].mean(),
            'smd_after':        _smd(x[m_treated], x[m_control], sd),
        })
    return pd.DataFrame(rows)


# ── ATT estimation ────────────────────────────────────────────────────────────

def _compute_att(targets_dict, m_treated, m_control, targets):
    """
    Paired mean difference (High − Low SES) on matched pairs, with paired t-test.
    `targets` selects which outcomes belong to this matched sample.
    """
    records = []
    for target in targets:
        label = TARGET_LABELS[target]
        y     = targets_dict[target]
        y_t = y[m_treated].astype(float)
        y_c = y[m_control].astype(float)

        valid   = ~(np.isnan(y_t) | np.isnan(y_c))
        y_t, y_c = y_t[valid], y_c[valid]
        n = int(valid.sum())
        if n < 10:
            continue

        diff    = y_t - y_c
        att     = diff.mean()
        se      = diff.std(ddof=1) / np.sqrt(n)
        _, p    = stats.ttest_rel(y_t, y_c)

        records.append({
            'target':  target,
            'label':   label,
            'att':     att,
            'ci_low':  att - 1.96 * se,
            'ci_high': att + 1.96 * se,
            'p':       p,
            'n_pairs': n,
        })

    cols = ['target', 'label', 'att', 'ci_low', 'ci_high', 'p', 'n_pairs']
    return pd.DataFrame(records, columns=cols).set_index('target')


def _adjust_pvalues(att_df):
    """
    Benjamini-Hochberg FDR over the adopters' targets. `adoption` is the primary
    outcome: it sits outside the family and is reported unadjusted (q = p).
    """
    att_df = att_df.copy()
    att_df['q'] = att_df['p']

    fam = att_df['sample'] == 'adopters'
    if fam.any():
        att_df.loc[fam, 'q'] = multipletests(
            att_df.loc[fam, 'p'].values, alpha=FDR_ALPHA, method='fdr_bh'
        )[1]

    n_raw = int((att_df.loc[fam, 'p'] < FDR_ALPHA).sum())
    n_adj = int((att_df.loc[fam, 'q'] < FDR_ALPHA).sum())
    print(f"\n  BH-FDR over {int(fam.sum())} adopter outcomes "
          f"(adoption tested separately as primary): "
          f"{n_adj} significant at q<{FDR_ALPHA}, was {n_raw} unadjusted")
    return att_df


# ── plotting ──────────────────────────────────────────────────────────────────

def _fmt_pairs(n_pairs):
    values = sorted(set(int(n) for n in n_pairs))
    return f"{values[0]:,}" if len(values) == 1 else f"{values[0]:,}–{values[-1]:,}"


def _plot_forest(att_df, out_dir):
    # y increases upwards: the adopter-only outcomes (AI engagement) go at the
    # bottom and the full-sample outcome (AI adoption) on top. Each block gets a
    # header in its colour (name and number of matched pairs; the unit of the ATT
    # is given in the caption). Within each block the outcomes stay sorted by
    # effect size.
    is_full = att_df['sample'] == 'full sample'
    blocks = [
        # sample, outcomes, header
        ('adopters',    att_df[~is_full].sort_values('att'),
         'AI engagement (adopters only, {n} matched pairs)'),
        ('full sample', att_df[is_full].sort_values('att'),
         'AI adoption ({n} matched pairs)'),
    ]
    HEADER_GAP = 0.55   # top row of a block to the base of its header, in rows
    HEADER_H   = 0.40   # height of the header text, in rows
    HEADER_X   = 0.004  # header starts just to the right of the 0.0 line (data units)

    rows, headers, separators, y_cursor = [], [], [], 0.0
    for sample, block, title in blocks:
        if block.empty:
            continue
        ys = y_cursor + np.arange(len(block))
        y_head = ys[-1] + HEADER_GAP
        headers.append((sample, y_head, title.format(n=_fmt_pairs(block['n_pairs']))))
        rows.append(block.assign(y=ys))
        separators.append(y_head + HEADER_H + 0.25)   # between this block and the next
        y_cursor = y_head + HEADER_H + 0.6            # first row of the next block
    att_df = pd.concat(rows)
    y_arr  = att_df['y'].values
    y_top  = headers[-1][1] + HEADER_H + 0.15

    sns.set_context("talk")
    sns.set_style("whitegrid")
    fig, ax = plt.subplots(figsize=(11, max(6.5, (y_top + 0.6) * 0.72)))

    # One colour per matched sample: 'adoption' comes from the full-sample
    # match, every other outcome from the adopter-only match.
    colors = att_df['sample'].map(COLOR).values

    ax.hlines(y_arr, att_df['ci_low'], att_df['ci_high'],
              colors=colors, linewidth=3, zorder=2)

    # Significance is read off the BH-adjusted q, not the raw p; for the
    # pre-specified primary outcome q is just p carried through unadjusted.
    sig = (att_df['q'] < FDR_ALPHA).values
    ax.scatter(att_df.loc[ sig, 'att'], y_arr[ sig],
               facecolors=colors[ sig], edgecolors=colors[ sig], s=280, zorder=3)
    ax.scatter(att_df.loc[~sig, 'att'], y_arr[~sig],
               facecolors='white', edgecolors=colors[~sig], s=280, zorder=3,
               linewidths=2)

    # headers (data coordinates in both directions)
    for sample, y_head, title in headers:
        ax.text(HEADER_X, y_head, title, ha='left', va='bottom',
                color=COLOR[sample], fontsize=17, fontweight='bold')

    # dashed rule between the two blocks (none after the last one)
    for y_sep in separators[:-1]:
        ax.axhline(y_sep, color='grey', linestyle='--', linewidth=1.5, alpha=0.9, zorder=1)

    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.8)
    ax.set_ylim(-0.6, y_top)
    ax.set_yticks(y_arr)
    ax.set_yticklabels(att_df['label'].tolist(), fontsize=20)
    ax.set_xlabel('ATT: (High − Low SES)', fontsize=18)
    ax.grid(True, axis='x', linestyle='--', linewidth=0.8, alpha=0.8)
    ax.grid(False, axis='y')

    sns.despine(ax=ax)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f'psm_forest.pdf')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved  → {out_path}")


def _plot_support(samples, out_dir):
    """Propensity-score histogram by SES group, one panel per matched sample,
    with the common-support bounds marked."""
    sns.set_context("talk")
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(len(samples), 1, squeeze=False,
                             figsize=(11, 4.5 * len(samples)))

    # Colour separates the SES groups within a panel here, not the samples as
    # it does in the forest plot; the panels themselves are the samples.
    c_high, c_low = COLOR['full sample'], COLOR['adopters']

    for ax, s in zip(axes[:, 0], samples):
        ps, t, sup = s['ps'], s['treatment'], s['support']
        bins = np.linspace(ps.min(), ps.max(), 41)

        ax.hist(ps[t == 1], bins=bins, color=c_high, alpha=0.6,
                label='High SES (treated)')
        ax.hist(ps[t == 0], bins=bins, color=c_low, alpha=0.6,
                label='Low SES (control)')
        for bound in (sup['lo'], sup['hi']):
            ax.axvline(bound, color='black', linestyle='--', linewidth=1.5)

        ax.set_title(f"{s['name']} — support [{sup['lo']:.3f}, {sup['hi']:.3f}], "
                     f"{sup['pct_off']:.1f}% of units off support",
                     fontsize=17, pad=10)
        ax.set_ylabel('Respondents', fontsize=15)
        ax.legend(fontsize=14, framealpha=0.8)
        ax.grid(True, axis='y', linestyle='--', linewidth=0.8, alpha=0.8)
        ax.grid(False, axis='x')
        sns.despine(ax=ax)

    axes[-1, 0].set_xlabel('Propensity score  P(High SES | X)', fontsize=16)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f'psm_support.pdf')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved  → {out_path}")


# ── summary ───────────────────────────────────────────────────────────────────

def _write_summary(att_df, samples, out_dir):
    path = os.path.join(out_dir, f'psm_summary.txt')
    with open(path, 'w') as f:
        f.write(f"PSM Summary — \n{'=' * 60}\n\n")

        for s in samples:
            bal = s['balance']
            f.write(f"[{s['name']}]\n")
            f.write(f"  High SES (treated): {s['n_treated']}\n")
            f.write(f"  Matched pairs:      {s['n_matched']}\n")
            f.write(f"  Balance (max |SMD|): "
                    f"before={bal['smd_before'].abs().max():.3f}, "
                    f"after={bal['smd_after'].abs().max():.3f}\n")
            f.write(f"  Covariates |SMD| > 0.1 after matching: "
                    f"{(bal['smd_after'].abs() > 0.1).sum()}\n")

            sup = s['support']
            f.write(f"  Common support (min–max): "
                    f"[{sup['lo']:.3f}, {sup['hi']:.3f}]\n")
            f.write(f"  Off support: {sup['n_off']} units ({sup['pct_off']:.1f}%), "
                    f"of which {sup['n_off_treated']} treated "
                    f"({sup['pct_off_treated']:.1f}% of treated)\n\n")

        f.write("Common support is the propensity-score interval where both SES\n"
                "groups are represented (min–max rule). It is reported as a\n"
                "diagnostic: no unit is dropped on that basis, so the ATTs below\n"
                "are unchanged by it.\n\n")

        f.write("Outcomes matched within 'adopters' are effects conditional on\n"
                "adoption, which SES itself affects — not ATTs on the full sample.\n\n")

        n_fam = int((att_df['sample'] == 'adopters').sum())
        f.write(f"Multiplicity: AI Adoption is the primary outcome, tested on\n"
                f"its own and reported unadjusted. The {n_fam} adopter outcomes\n"
                f"form the secondary family; q is the Benjamini-Hochberg\n"
                f"FDR-adjusted p over that family. * marks q < {FDR_ALPHA}.\n\n")

        f.write(f"{'Outcome':<30} {'ATT':>8} {'95% CI':>22} {'p':>8} {'q':>9} "
                f"{'n':>6}  {'sample':<12}\n")
        f.write('-' * 102 + '\n')
        for _, row in att_df.sort_values('att', ascending=False).iterrows():
            sig = '*' if row['q'] < FDR_ALPHA else ' '
            ci  = f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
            q   = f"{row['q']:.3f}" if row['sample'] == 'adopters' else 'primary'
            f.write(f"{row['label']:<30} {row['att']:>+8.3f} {ci:>22} "
                    f"{row['p']:>8.3f} {q:>8}{sig} {row['n_pairs']:>6}  "
                    f"{row['sample']:<12}\n")
    print(f"  Summary → {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def run_psm():

    # load the data
    df = load_data('all')
    df = prep_variables(df)

    features   = config('DEMOGRAPHIC_PMS').split(';') # -SES, +country

    # prepare the data and set High SES to treatment and Low SES to control group
    valid_mask = df[features + ['ses-group']].notna().all(axis=1)
    df_clean   = df[valid_mask].reset_index(drop=True)
    n_dropped  = len(df) - len(df_clean)
    print(f"   Dropped {n_dropped} of {len(df)} rows with missing covariates or SES group")
    treatment = (df_clean['ses-group'] == 'High').astype(int).values
    print(f"   High SES (treated): {treatment.sum()}, "
          f"Low SES (control): {(1 - treatment).sum()}")

    targets_dict = _prepare_targets(df_clean)

    # Two matched samples. `adoption` is observed for everyone, so it is matched
    # on the full sample. AI perception and frequency were only asked to
    # adopters, so they are matched within the adopter subsample.
    runs = [
        ('full sample', np.arange(len(df_clean)), ['adoption']),
        ('adopters',    np.where(df_clean['adoption'].values == 1)[0],
                        [t for t in TARGET_LABELS if t != 'adoption']),
    ]

    att_parts, samples = [], []
    for name, pos, targets in runs:
        print(f"\n  Matching — {name} ({len(pos)} rows, "
              f"outcomes: {', '.join(targets)})")

        balance_df, m_treated, m_control, n_treated, ps, t_sub = _run_matching(
            df_clean, treatment, features, pos
        )
        print(f"   Matched pairs: {len(m_treated)} (of {n_treated} treated)")

        support = _common_support(ps, t_sub)
        print(f"   Common support: [{support['lo']:.3f}, {support['hi']:.3f}], "
              f"{support['n_off']} units off support "
              f"({support['pct_off']:.1f}%)")

        att = _compute_att(targets_dict, m_treated, m_control, targets)
        att['sample'] = name
        att_parts.append(att)

        balance_df.insert(0, 'sample', name)
        samples.append({'name': name, 'balance': balance_df,
                        'n_treated': n_treated, 'n_matched': len(m_treated),
                        'support': support, 'ps': ps, 'treatment': t_sub})

    att_df     = _adjust_pvalues(pd.concat(att_parts))
    balance_df = pd.concat([s['balance'] for s in samples], ignore_index=True)

    out_dir = os.path.join('results', 'psm')
    os.makedirs(out_dir, exist_ok=True)
    _plot_forest(att_df, out_dir)
    _plot_support(samples, out_dir)
    balance_df.to_csv(
        os.path.join(out_dir, f'psm_balance.csv'), index=False
    )
    _write_summary(att_df, samples, out_dir)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    run_psm()
