
| Column | Description | Possible values |
|---|---|---|
| `id` | Respondent ID | unique identifier |
| `Duration (in seconds)` | Time taken to complete the survey | numeric, seconds |
| `UserLanguage` | Language the survey was taken in |  |
| `income` | Income level | Low, Middle, High |
| `gender` | Gender | Non-Woman, Woman (raw responses collapsed to this binary) |
| `age` | Age bracket | 18-29, 30-44, 45-59, 60-74, 75+ |
| `residence` | Type of area the respondent lives in | 4 areas per country |
| `screening` | Whether the respondent has ever used any AI chatbots | AI tool list + never + other |
| `screening_7_TEXT` | Write-in answer for the "Other" option of `screening` | free text |
| `NA-reasons` | Reasons given for not using AI chatbots |  |
| `NA-reasons_8_TEXT` | Write-in answer for the "Other" option of `NA-reasons` | free text |
| `NA-2_1` to `NA-2_8` | Non-adopter follow-up questions on tasks in daily life | Never or rarely, Sometimes, Daily or very often |
| `NA-2_9` | Attention check (non-adopters) |  |
| `NA-3_1` to `NA-3_8` | Non-adopter follow-up questions on willingness to use AI | Unlikely, Neither likely nor unlikely, Likely |
| `A-freqJ` | How often the respondent uses AI chatbots for job/studies | 5-point scale: Never, Less than once per month, A couple of times per month, A couple of times per week, Every day or almost every day |
| `A-freqP` | How often the respondent uses AI chatbots in personal life | same 5-point scale as `A-freqJ` |
| `account` | Type of AI chatbot account | I'm not sure, No, Yes a free one, Yes a paid one |
| `UC:Translation`, `UC:Textual`, `UC:Casual conversation`, `UC:Technical tasks`, `UC:Information seeking`, `UC:Image generation`, `UC:Seeking advice`, `UC:Emotional support`, `UC:Other` | Contexts in which the respondent uses each use case | free text mentioning "For my job or studies" and/or "In my personal daily life" (multi-select) |
| `A-UC_9_TEXT` | Write-in answer for the "Other" use case (`UC:Other`) | free text |
| `PE-1`, `PE-2`, `PUJ-1`, `PUJ-2`, `PUP-1`, `PUP-2`, `PEU-1`, `PEU-2` | Ratings behind the PE, PUJ, PUP and PEU scales below (two items per scale) | 5-point scale (Strongly disagree … Strongly agree) |
| `AC-1` | Attention check (adopters) |  |
| `education` | Highest education completed | Up to lower secondary, High school/vocational, University (grouped from 7 raw levels: Primary school, Lower secondary school, High school, Professional/Vocational studies, Bachelor degree, Master degree, PhD) |
| `subject` | Field of study/subject | List from ESCO taxonomy |
| `subject_13_TEXT` | Write-in answer for the "Other field" option of `subject` | free text |
| `community` | Type of community the respondent lives in | Urban, Suburban, Rural |
| `SES` | Self-identified social class | Lower class, Middle class, Upper class |
| `DL-1` to `DL-5` | Self-rated understanding of 5 digital literacy topics | stored as 0–4: 0 = no understanding, 1 = little, 2 = some, 3 = good, 4 = full understanding |
| `PL-1` | Political leaning: individuals vs. government responsibility | raw scale 0–10, bucketed into individuals (≤3), ambivalent (4–6), government (>6) |
| `PL-2` | Political leaning: traditions vs. openness to change | raw scale 0–10, bucketed into traditions (≤3), ambivalent (4–6), open to change (>6) |
| `comment` | Respondent's free-form comment | free text |
| `country` | Respondent's country | france, germany, italy, netherlands, spain, uk |
| `adoption` | Whether the respondent has ever used AI chatbots | 0 = never used, 1 = used |
| `freqJ` | Usage frequency for job/studies | Mapped from A-freqJ to Never, Rarely, Frequently |
| `freqP` | Usage frequency in personal life | Mapped from A-freqP to Never, Rarely, Frequently |
| `ses-index` | Average of `income`, `education`, and `SES`, each recoded to 0/1/2 (low/mid/high) so all three carry equal weight | numeric, 0–2 |
| `ses-group` | Split of `ses-index` at the sample's median value: at or below the median → Low, above it → High | Low, High |
| `DL-index` | Average of `DL-1`-`DL-5` (over however many of the 5 were answered), then split into 3 groups of roughly equal size by percentile (not fixed score cutoffs); heavy ties in the scores can make the 3 groups uneven or collapse into fewer | low, medium, high |
| `UC:<name>-job` / `UC:<name>-personal` (one pair per use case, 9 use cases → 18 columns) | Whether the respondent uses that AI use case for job/studies, and separately for personal life | 0 or 1 |
| `PE`, `PUJ`, `PUP`, `PEU` | Overall stance on each perception scale | Disagree, Neither, Agree |
| `ai-group` | Whether AI engagement is low or high, comparing all respondents (non-adopters included at 0) | Low, High |
| `freq` | Overall usage frequency combining job and personal use | Rarely, Frequently |
| `PU` | Overall perceived usefulness combining job and personal use | Low, High |
