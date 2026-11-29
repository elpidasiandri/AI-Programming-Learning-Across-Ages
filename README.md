# ICONEST 2027 empirical analysis (working research artifact)

Original secondary analysis of the Stack Overflow Developer Survey 2026. The original respondent-level CSV is not redistributed.

1. Download survey_results_public.csv from https://github.com/StackExchange/Survey/tree/main/packages/archive/2026.
2. Install Python requirements: `python -m pip install -r requirements.txt`.
3. Create a local `data/` directory and place the official file at `data/survey_results_public.csv`.
4. Run: `python src/run_analysis.py data/survey_results_public.csv --output outputs`.

The script writes age-specific tables, exploratory cluster summaries, held-out model results, metadata, and four figures to the chosen output folder. The committed `results/` files are the documented outputs from the accompanying manuscript.

**Research title:** Learning to Code in the Age of AI: Age-Related Differences in Learning Strategies and AI Adoption Among Software Developers.

The data are voluntary and cross-sectional. AI selection as a programming-learning resource is **not** a measure of skill, dependence, or learning outcomes. Age groups are the survey’s broad categories. `KMeans(k=4)` is an exploratory resource co-selection summary, not a validated typology. Models are evaluated on one stratified holdout split; further validation is needed. The reported percentages describe self-reported learning-resource choices, not measured learning gains.

The repository contains the analysis code, aggregate tables, plotted results and run instructions. It does not redistribute respondent-level data.
