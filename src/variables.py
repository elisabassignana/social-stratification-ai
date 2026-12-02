import numpy as np
import pandas as pd
from decouple import config

# ---------------------------------------------------------------------------
# Value mappings
# ---------------------------------------------------------------------------

EDUCATION_GROUP_MAP = {
    "Primary school": "Up to lower secondary",
    "Lower secondary school": "Up to lower secondary",
    "High school": "High school, vocational",
    "Professional/Vocational studies": "High school, vocational",
    "Bachelor degree": "University",
    "Master degree": "University",
    "PhD": "University",
}

# for the ses-index (all variables scaled within the same range 
# to have equal weight in the final index)
INCOME_CODE_MAP = {"Low": 0, "Middle": 1, "High": 2}
SES_CODE_MAP = {"Lower class": 0, "Middle class": 1, "Upper class": 2}
EDUCATION_CODE_MAP = {"Up to lower secondary": 0, "High school, vocational": 1, "University": 2}

DL_LEVEL_MAP = {
    "no understanding": 0,
    "little": 1,
    "some": 2,
    "good": 3,
    "full understanding": 4,
}

FREQ_MAP = {
    "Never": "Never",
    "Less than once per month": "Rarely",
    "A couple of times per month": "Rarely",
    "A couple of times per week": "Frequently",
    "Every day or almost every day": "Frequently",
}

FREQ_CODE_MAP = {
    "Never": 0,
    "Less than once per month": 1,
    "A couple of times per month": 2,
    "A couple of times per week": 3,
    "Every day or almost every day": 4,
}

PERCEPTION_CODE_MAP = {
    "Strongly disagree": 0,
    "Somewhat disagree": 1,
    "Neither agree nor disagree": 2,
    "Somewhat agree": 3,
    "Strongly agree": 4,

    "Extremely dissatisfied": 0,
    "Somewhat dissatisfied": 1,
    "Neither satisfied nor dissatisfied": 2,
    "Somewhat satisfied": 3,
    "Extremely satisfied": 4,
}

PERCEPTION_GROUPS = {
    "PE": ["PE-1", "PE-2"],
    "PUJ": ["PUJ-1", "PUJ-2"],
    "PUP": ["PUP-1", "PUP-2"],
    "PEU": ["PEU-1", "PEU-2"],
}


# ---------------------------------------------------------------------------
# Row-wise classifiers
# ---------------------------------------------------------------------------


def _classify_pl1(val):
    if val <= 3:
        return "individuals"
    if val <= 6:
        return "ambivalent"
    return "government"


def _classify_pl2(val):
    if val <= 3:
        return "traditions"
    if val <= 6:
        return "ambivalent"
    return "open to change"

# avg is: 0 < avg < 4 . Values around 2 (1.5 to 2.5) are Neither
def _rebin_perception(avg):
    if pd.isna(avg):
        return pd.NA
    if avg <= 1.5:
        return "Disagree"
    if avg < 2.5:
        return "Neither"
    return "Agree"


def _aggregate_freq(row):

    j, p = row["freqJ"], row["freqP"]
    if pd.isna(j) or pd.isna(p):
        return pd.NA
    if j in ("Never", "Rarely") and p in ("Never", "Rarely"):
        return "Rarely"
    return "Frequently"


def _aggregate_usefulness(row):

    j, p = row["PUJ"], row["PUP"]
    if pd.isna(j) or pd.isna(p):
        return pd.NA
    if j == "Agree" or p == "Agree":
        return "High"
    return "Low"


def _classify_median(val, median):
    if pd.isna(val):
        return pd.NA
    return "Low" if val <= median else "High"


def _scale_numeric_avg(df, items):
    """Mean of the 0-4 recoded Likert items making up a perception scale."""
    raw_cols = [f"{item}" for item in items]
    numeric = df[raw_cols].apply(lambda col: col.map(PERCEPTION_CODE_MAP))
    return numeric.mean(axis=1)


# ---------------------------------------------------------------------------
# Preparation steps
# ---------------------------------------------------------------------------

def _add_adoption(df):
    df['adoption'] = np.where(df['screening'] == "I never used AI chatbots", 0, 1)
    return df


def _add_frequency(df):

    df['freqJ'] = pd.Categorical(df['A-freqJ'].map(FREQ_MAP),
                                  categories=["Never", "Rarely", "Frequently"], ordered=True)
    df['freqP'] = pd.Categorical(df['A-freqP'].map(FREQ_MAP),
                                  categories=["Never", "Rarely", "Frequently"], ordered=True)

    mask = (df['freqJ'] == 'Never') & (df['freqP'] == 'Never')
    print(f"  Removing {mask.sum()} rows where freqJ=Never and freqP=Never")
    return df[~mask].reset_index(drop=True)


def _add_demographics(df):

    df['income'] = pd.Categorical(df['income'], 
                                  categories=config('income').split(';'), 
                                  ordered=True)

    # re-bin gender into binary
    df['gender'] = np.where(df['gender'] == "Woman", "Woman", "Non-Woman")
    df['gender'] = pd.Categorical(df['gender'], categories=["Non-Woman", "Woman"])

    df['age'] = pd.Categorical(df['age'], 
                               categories=config('age').split(';'), 
                               ordered=True)
    
    df['SES'] = pd.Categorical(df['SES'], 
                               categories=config('SES').split(';'),
                               ordered=True)

    df['education'] = pd.Categorical(
        df['education'].map(EDUCATION_GROUP_MAP),
        categories=config('education').split(';'),
        ordered=True,
    )

    df['community'] = pd.Categorical(df['community'])
    df['subject'] = pd.Categorical(df['subject'])
    df['residence'] = pd.Categorical(df['residence'])

    df['country'] = pd.Categorical(df['country'], 
                                   categories=config('country').split(';'))

    return df


def _add_ses_index(df):
    """SES index: income + education + SES, averaged. All three are scaled 
    to be within the same 0-2 range."""
    income_code = df['income'].astype(object).map(INCOME_CODE_MAP)
    education_code = df['education'].astype(object).map(EDUCATION_CODE_MAP)
    ses_code = df['SES'].astype(object).map(SES_CODE_MAP)

    df['ses-index'] = pd.concat([income_code, education_code, ses_code], axis=1).mean(axis=1)

    # add the ses-group based on median of ses-index
    med_ses = np.nanmedian(df['ses-index'])
    df['ses-group'] = pd.Categorical(
        df['ses-index'].apply(lambda v: _classify_median(v, med_ses)),
        categories=["Low", "High"],
        ordered=True,
    )
    return df


def _add_digital_literacy_index(df):

    DL_COLS = ["DL-1", "DL-2", "DL-3", "DL-4", "DL-5"]

    for col in DL_COLS:
        df[col] = df[col].str.strip().str.lower().map(DL_LEVEL_MAP)

    # DL-index: mean of the 5 items split into tertiles
    dl_avg = df[DL_COLS].mean(axis=1)
    df['DL-index'] = pd.Categorical(
        pd.qcut(dl_avg, q=3, labels=config('DL-index').split(';'), duplicates='drop'),
        categories=config('DL-index').split(';'),
        ordered=True,
    )
    return df


def _add_political_leaning(df):

    for col in ['PL-1', 'PL-2']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['PL-1'] = pd.Categorical(df['PL-1'].apply(_classify_pl1),
                                 categories=config('PL-1').split(';'), 
                                 ordered=True)
    df['PL-2'] = pd.Categorical(df['PL-2'].apply(_classify_pl2),
                                 categories=config('PL-2').split(';'),
                                 ordered=True)
    return df


def _add_account_type(df):

    df['account'] = pd.Categorical(df['account'],
                                   categories=config('account').split(";"), 
                                   ordered=True)
    return df


def _add_usecase_features(df):
    usecases = config("usecases").split(";")
    uc_cols = [f"UC:{name}" for name in usecases]

    for col in uc_cols:
        # Binary: used for job/studies
        df[f"{col}-job"] = df[col].apply(
            lambda x: 1 if isinstance(x, str) and "For my job or studies" in x else 0
        ).astype(float)

        # Binary: used for personal life
        df[f"{col}-personal"] = df[col].apply(
            lambda x: 1 if isinstance(x, str) and "In my personal daily life" in x else 0
        ).astype(float)

    return df


def _add_perception_aggregates(df):

    for scale, items in PERCEPTION_GROUPS.items():
        avg = _scale_numeric_avg(df, items)
        df[scale] = pd.Categorical(
            avg.map(_rebin_perception),
            categories=config('perception').split(';'),
            ordered=True,
        )
    return df


def _add_ai_index(df):
    """AI engagement index: mean of numeric scale scores across PE, PUJ,
    PUP, PEU plus freqJ/freqP (mapped to a 0-4 scale). Range 0-4, same as
    the raw Likert items. Forced to 0 for non-adopters."""
    scale_avgs = [_scale_numeric_avg(df, items) for items in PERCEPTION_GROUPS.values()]

    # get the requency from the original values
    freq_numeric = pd.DataFrame({
        'freqJ': df['A-freqJ'].map(FREQ_CODE_MAP),
        'freqP': df['A-freqP'].map(FREQ_CODE_MAP),
    })

    df['ai-index'] = pd.concat(
        scale_avgs + [freq_numeric['freqJ'], freq_numeric['freqP']], axis=1
    ).mean(axis=1)

    # adding ai-index set to 0 for non-adopters
    df.loc[df['adoption'] == 0, 'ai-index'] = 0.0

    # ai-group: low/high split on ai-index (median),
    # non-adopters included as 0
    med_ai = np.nanmedian(df['ai-index'])
    df['ai-group'] = pd.Categorical(
        df['ai-index'].apply(lambda v: _classify_median(v, med_ai)),
        categories=["Low", "High"],
    )

    return df


def _add_aggregated_frequency(df):
    df['freq'] = pd.Categorical(
        df.apply(_aggregate_freq, axis=1),
        categories=["Rarely", "Frequently"],
    )
    return df


def _add_aggregated_usefulness(df):
    df['PU'] = pd.Categorical(
        df.apply(_aggregate_usefulness, axis=1),
        categories=["Low", "High"],
    )
    return df


def prep_variables(df):
    df = _add_adoption(df)
    df = _add_frequency(df)

    df = _add_demographics(df)
    df = _add_ses_index(df)
    df = _add_digital_literacy_index(df)
    df = _add_political_leaning(df)
    df = _add_account_type(df)

    df = _add_usecase_features(df)

    df = _add_perception_aggregates(df)
    df = _add_ai_index(df)

    df = _add_aggregated_frequency(df)
    df = _add_aggregated_usefulness(df)

    return df
