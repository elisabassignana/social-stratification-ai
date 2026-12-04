# The Social Stratification of AI

Code, data and results of the survey on AI chatbot use and socioeconomic status (SES) in six countries (UK, Netherlands, Germany, France, Spain, Italy): 3,549 respondents in the combined file.

## Repository structure

| Folder / file | Content |
|---|---|
| `data/` | One raw CSV per country (`france.csv`, `germany.csv`, `italy.csv`, `netherlands.csv`, `spain.csv`, `uk.csv`) and `all_countries.csv`, the six countries combined with the derived variables (95 columns) |
| `data/README.md` | Description of every column in the processed file (`all_countries.csv`), including the derived ones |
| `survey/translations/` | Questionnaire in each survey language (DE, ES, FR, IT, NL) |
| `survey/informed consent/` | Informed consent forms in each survey language |
| `src/` | Analysis code (see below) |
| `results/` | Figures and tables produced by the code |
| `.env` | Variable groups read through `python-decouple` (countries, category orders, SES/demographic features, non-adopter reasons, use cases). Must be present for the scripts to run |

## Code

Scripts are run from the repository root as modules, e.g. `python -m src.regressions.regression_combined --country all`.

Shared helpers:
- `src/utils.py`: loads the raw country CSVs (`load_data`).
- `src/variables.py`: builds the derived variables from the raw data (`prep_variables`): adoption, frequency, SES index and group, digital-literacy index, political leaning, use-case flags, perception scales, AI index.

| Script | What it does |
|---|---|
| `src/regressions/regression_combined.py` | Regressions of adoption and engagement on the SES indicators (or all demographics) |
| `src/regressions/gvif_check.py` | Multicollinearity check (GVIF) of the regression models |
| `src/psm/psm_analysis.py` | Propensity score matching of High vs. Low SES (1:1 greedy, caliper), covariate balance, common support, ATTs with FDR correction |
| `src/non-adopters/na_users.py` | Reasons for not using AI chatbots, by SES group or by one SES indicator |
| `src/non-adopters/na_tasks.py` | Non-adopters: tasks in daily life (NA-2) and willingness to use AI (NA-3) by SES |
| `src/statistics/time.py` | Survey completion time of adopters vs. non-adopters |
| `src/statistics/participants.ipynb`, `screening.ipynb`, `account.ipynb`, `use_cases.ipynb`, `ses_ai_index.ipynb` | Descriptive statistics: sample, screening question, account type, use cases, SES vs. AI engagement |



## Setup

Python 3.12 with `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `matplotlib`, `seaborn` and `python-decouple`. The notebooks also need `jupyter`.

## License

GNU General Public License v3.0, see `LICENSE`. The survey data in `data/` is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0) (see `LICENSE-DATA`).
