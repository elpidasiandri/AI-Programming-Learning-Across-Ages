# Learning to Code in the Age of AI

**Age-Related Differences in Learning Strategies and AI Adoption Among Software Developers**

Reproducible secondary analysis of the **2026 Stack Overflow Developer Survey**, accompanying a research manuscript prepared for **ICONEST 2027**. The analysis investigates how developers of different ages acquire coding skills, combine AI with other learning resources, and differ in their reported use of AI-assisted learning.

> **Important:** The results describe self-reported survey responses. Selecting AI as a learning method does not establish stronger learning outcomes, skill loss, or AI dependency. This is an observational, cross-sectional study.

## Research questions

- **RQ1 — Learning activity:** How does reported learning of new programming skills differ across developer age groups?
- **RQ2 — Learning resources:** How does use of AI as a programming-learning resource vary by age, and how is it combined with other sources?
- **RQ3 — Learning-resource profiles:** What exploratory patterns of resource co-selection can be identified?
- **RQ4 — Predictive modeling:** To what extent can survey characteristics predict whether developers select AI as a programming-learning resource?

## Dataset and analysis sample

Source: [Stack Overflow Developer Survey 2026](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026).

| Analysis stage | Respondents |
| --- | ---: |
| Original survey records | 30,903 |
| Eligible adult respondents who primarily write code | 22,644 |
| Valid responses for learning activity | 21,481 |
| Respondents reporting learning resources | **10,718** |
| Complete cases for adjusted age analysis | 9,616 |
| Held-out machine-learning test sample | 2,144 |

The original respondent-level CSV is not redistributed. Filtering decisions and output definitions are documented in [`src/run_analysis.py`](src/run_analysis.py) and [`results/Analysis_Metadata.json`](results/Analysis_Metadata.json).

## Key findings and figures

### Figure 1 — Learning a new programming skill by age

Respondents aged **18–24** most frequently reported learning a new coding skill during the preceding year (**68.4%**) among the age groups analyzed.

![Reported acquisition of new programming skills by age group](results/Figure_1_Learning_Activity_By_Age.png)

[View the underlying table](results/Table_1_Learning_Activity_By_Age.csv)

### Figure 2 — Learning resources by age group

Among respondents who reported their learning methods, AI was selected by **49.6%** of 18–24-year-olds, **55.7%** of 25–34-year-olds, and **59.5%** of 35–44-year-olds.

| Age group | Respondents | Selected AI | AI as only selected method | Mean selected methods |
| --- | ---: | ---: | ---: | ---: |
| 18–24 | 2,089 | 49.6% | **1.8%** | **4.20** |
| 25–34 | 3,553 | 55.7% | 3.4% | 3.93 |
| 35–44 | 2,894 | 59.5% | **4.7%** | **3.64** |
| 45–54 | 1,415 | 56.7% | **5.2%** | 3.69 |
| 55–64 | 588 | 53.7% | 6.6% | 3.66 |
| 65+ | 179 | 44.7% | **6.1%** | 3.28 |

**Counting correction (December 2026):** The survey contains 13 distinct `LearnCodeHow` response categories. AI-only percentages and mean numbers of selected methods were recalculated using **all 13 choices**, including Coding bootcamp and Other, please specify. An earlier version considered only the 11 categories used for exploratory clustering, overstating some AI-only rates. The eleven-category cluster analysis is deliberately unchanged. [All 13 response categories](results/Table_9_All_13_Learning_Resource_Choices.csv).

The age–AI-learning association was statistically detectable but small (**chi-square = 58.19**, df = 5, p < .001; **Cramér's V = 0.074**). The heatmap below compares multiple learning resources; because respondents could choose more than one, percentages do not sum to 100%.

![Learning-resource selection rates by age group](results/Figure_2_Resources_Heatmap.png)

[AI-learning percentages CSV](results/Table_2_AI_Learning_By_Age.csv) · [Learning-resource heatmap data CSV](results/Table_3_Resources_By_Age.csv)

### Figure 3 — Exploratory learning-resource profiles

Exploratory **K-means clustering (k = 4)** was applied to reported combinations of learning resources among **10,718** respondents. The resulting profiles summarize co-selection patterns, rather than validated learner personalities or educational outcomes.

![Exploratory learning-resource profiles](results/Figure_3_Learning_Profiles.png)

[Profile descriptions CSV](results/Table_5_Exploratory_Learning_Profiles.csv) · [Profiles by age CSV](results/Table_6_Profiles_By_Age.csv)

### Figure 4 — Machine-learning model comparison

The binary target indicates **whether AI was selected as a programming-learning resource**. The analysis used a stratified 80/20 split (**8,574** training; **2,144** held-out test respondents).

| Model | Accuracy | Macro-F1 | Balanced accuracy | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.554 | 0.357 | 0.500 | 0.500 |
| **Logistic regression** | **0.651** | **0.620** | **0.627** | 0.678 |
| Random forest | 0.646 | 0.619 | 0.624 | **0.678** |

![Held-out machine-learning comparison](results/Figure_4_Classification_Results.png)

Predictive performance was moderate. A classification result should not be interpreted as a measure of coding skill or an individual's dependence on AI.

[Detailed model metrics CSV](results/Table_7_Heldout_Model_Comparison.csv) · [Adjusted age model CSV](results/Table_4_Age_Adjusted_Logistic_Odds_Ratios.csv)

### Training-only cross-validation and sensitivity checks

A stratified **five-fold cross-validation entirely within the original 8,574-respondent training partition** yielded the following macro-F1 results:

| Model | Background only | Background + LearnAI |
| --- | ---: | ---: |
| Logistic regression | 0.508 ± 0.014 | **0.616 ± 0.015** |
| Random forest | 0.507 ± 0.013 | **0.618 ± 0.009** |

On the untouched held-out test set, the Logistic Regression macro-F1 was 0.620 (95% bootstrap interval **0.599–0.639**) with LearnAI and 0.511 (interval **0.490–0.532**) without it. The paired improvement was **0.109** (95% bootstrap interval **0.084–0.133**; 1,000 resamples). These results suggest limited predictive utility of demographic and professional background variables alone. Bootstrap intervals reflect this test set and do not establish population representativeness.

[Five-fold CV table](results/Table_10_Training_5Fold_Cross_Validation.csv) · [Held-out bootstrap intervals](results/Table_11_Heldout_MacroF1_Bootstrap_CI.csv) · [Paired improvements](results/Table_12_LearnAI_Paired_Bootstrap_Gain.csv) · [Earlier held-out sensitivity results](results/Table_8_Sensitivity_Without_LearnAI.csv)

## Reproducing the research

1. Download `survey_results_public.csv` from the [official Stack Overflow 2026 survey archive](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026).
2. Place the downloaded file at `data/survey_results_public.csv` in your local repository copy.
3. Run the commands below from the project root:

```bash
python -m pip install -r requirements.txt
python src/run_analysis.py data/survey_results_public.csv --output outputs
python src/sensitivity_without_learnai.py data/survey_results_public.csv --output outputs/Table_8_Sensitivity_Without_LearnAI.csv
python src/validate_models.py data/survey_results_public.csv --output outputs
```

The script produces aggregate tables, figures, and metadata. The existing [`results/`](results/) directory contains the outputs referenced in the manuscript.

## Repository structure

```text
README.md
requirements.txt
src/
  run_analysis.py
  sensitivity_without_learnai.py
  validate_models.py
results/
  Analysis_Metadata.json
  Figure_1_Learning_Activity_By_Age.png
  Figure_2_Resources_Heatmap.png
  Figure_3_Learning_Profiles.png
  Figure_4_Classification_Results.png
  Table_1_Learning_Activity_By_Age.csv
  Table_2_AI_Learning_By_Age.csv
  Table_3_Resources_By_Age.csv
  Table_4_Age_Adjusted_Logistic_Odds_Ratios.csv
  Table_5_Exploratory_Learning_Profiles.csv
  Table_6_Profiles_By_Age.csv
  Table_7_Heldout_Model_Comparison.csv
  Table_8_Sensitivity_Without_LearnAI.csv
  Table_9_All_13_Learning_Resource_Choices.csv
  Table_10_Training_5Fold_Cross_Validation.csv
  Table_11_Heldout_MacroF1_Bootstrap_CI.csv
  Table_12_LearnAI_Paired_Bootstrap_Gain.csv
```

## Interpretation and limitations

- The survey is voluntary and cross-sectional: associations do not establish causation.
- Age is available as broad bands, and is not identical to professional experience.
- The learning-method analysis includes only people who reported the relevant resources, not the entire developer population.
- Selecting only AI on a multi-select survey item does **not** measure psychological or practical dependence.
- Cluster labels describe exploratory patterns, not established types of learners.
- Model evaluation uses one held-out split, training-only five-fold CV, and held-out bootstrap intervals; no external validation dataset is available.
- The survey does **not** directly measure knowledge gain, code comprehension, or long-term skill retention.

## Attribution and research status

This independent research artifact uses the publicly available [Stack Overflow Developer Survey 2026](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026); it is not endorsed by Stack Overflow or Stack Exchange. The original dataset retains its own licensing and attribution terms.

**Status:** Supporting repository for a research manuscript in preparation for ICONEST 2027.
