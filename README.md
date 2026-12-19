# Lead Scoring on UCI Bank Marketing Data

A 0-100 lead scoring model that predicts conversion likelihood for direct marketing campaigns. Built with logistic regression on the UCI Bank Marketing dataset.

This project demonstrates the methodology I used to build a production lead scoring system at F Street, where the model achieved AUC 0.84 on 3,000+ loan applications and was deployed in HubSpot as a 0-100 scoring framework. The work here uses public data so the code and weights can be shared openly.

## Why lead scoring matters

Most sales and marketing teams operate with too many leads and too little time. A lead scoring model ranks leads so the team can prioritize the leads most likely to convert. The lift comes from two things: identifying high-intent prospects early and deprioritizing leads unlikely to convert.

## Results

On the UCI Bank Marketing dataset (45K records, 11.7 percent baseline conversion):

| Metric | Value |
|---|---|
| Test AUC, random 80/20 split | 0.91 |
| Test AUC without call duration (pre-contact) | 0.78 |
| AUC without call duration, trained on earlier calls and tested on later ones | 0.70 |
| Hot tier (80-100) conversion rate | 55.7 percent |
| Warm tier (60-79) conversion rate | 27.9 percent |
| Lukewarm tier (40-59) conversion rate | 14.7 percent |
| Cold tier (20-39) conversion rate | 6.0 percent |
| Frozen tier (0-19) conversion rate | 0.7 percent |

Tier conversion rates above are from the original model. In that model, the top decile converts at about 5x the baseline rate and the top 30 percent of leads hold 90 percent of conversions. Without call duration, the top decile still converts at about 4x the baseline and the top 30 percent hold about two-thirds of conversions.

![Conversion rate by lead tier](outputs/success_by_tier.png)

![ROC curve](outputs/roc_curve.png)

## How it works

1. **Feature engineering** turns raw inputs into business-meaningful buckets (age brackets, balance tiers, contact intensity, prior outcome categories)
2. **Logistic regression** is trained on the engineered features with class balancing
3. **Score conversion** maps the predicted probability to a 0-100 score
4. **Tier assignment** groups scores into Hot, Warm, Lukewarm, Cold, and Frozen tiers
5. **Validation** uses AUC, decile lift, and per-tier conversion rates

Logistic regression was chosen over more complex models because the coefficients are interpretable, which matters for explaining the system to non-technical stakeholders and shipping it to a CRM.

## Limitations

- **Call duration leaks the outcome.** It is the strongest feature, but it is only known after a call ends. Dropping it (both the raw value and the duration bucket) lowers test AUC from 0.91 to 0.78. The UCI documentation recommends discarding it for a realistic predictive model.
- **The data is ordered by time.** Rows run from May 2008 to November 2010, and the conversion rate rises from about 3 percent to about 50 percent over that period. A random split mixes periods, so the model can learn which months went well. Training on the first 80 percent of rows and testing on the rest, without call duration, gives an AUC of 0.70. The 5-fold cross-validation in `train.py` does not shuffle, so its folds are also blocks of time, which is why its mean AUC (0.72, plus or minus 0.14) is lower and more variable than the test AUC.
- **Scores are a ranking, not a probability.** Class balancing inflates the predicted probabilities (the average prediction is 30 percent against an 11.7 percent actual rate). A score of 80 means a lead ranks near the top, not that it has an 80 percent chance of converting.

## Project structure

```
Lead-Scoring-Bank-Marketing/
├── README.md
├── requirements.txt
├── data/
│   └── README.md              # Dataset download instructions
├── notebooks/
│   └── lead_scoring_analysis.ipynb
├── src/
│   ├── feature_engineering.py # Feature creation and bucketing
│   ├── model.py               # Model training pipeline
│   ├── scoring.py             # Probability to score conversion
│   ├── visualizations.py      # Chart generation
│   ├── compare_pre_contact.py # With vs without call duration, plus time-based check
│   └── train.py               # End-to-end training script
├── app/
│   └── streamlit_app.py       # Interactive demo
└── outputs/
    ├── score_distribution.png
    ├── roc_curve.png
    ├── success_by_tier.png
    └── feature_importance.png
```

## Setup

```bash
git clone https://github.com/HarshetAnand/Lead-Scoring-Bank-Marketing.git
cd Lead-Scoring-Bank-Marketing
pip install -r requirements.txt
```

Download the UCI Bank Marketing dataset (see `data/README.md`) and place `bank-full.csv` in the `data/` folder.

## Usage

**Train the model and generate charts**

```bash
python src/train.py
```

This loads the data, trains the model, prints metrics, generates charts in `outputs/`, and saves the trained model as `outputs/model.pkl`.

**Explore the analysis**

```bash
jupyter notebook notebooks/lead_scoring_analysis.ipynb
```

**Run the interactive demo**

```bash
streamlit run app/streamlit_app.py
```

The Streamlit app lets you input lead attributes and get a real-time score with tier classification.

**Compare with and without call duration**

```bash
python src/compare_pre_contact.py
```

Prints test AUC, cross-validation AUC, tier conversion rates, lift, and a time-based AUC for both versions.

## Key features

**Engineered features that drive lift**

- Prior campaign outcome (whether a previous campaign was successful)
- Contact intensity (combined campaign and previous contact counts)
- Call duration tiers (the strongest signal, but only known after the call; see Limitations)
- Balance and age brackets aligned with customer segments

**Production-ready scoring layer**

- Score bucketing logic separated from the model for easy iteration
- Tier definitions that map directly to sales workflows
- Decile analysis for lift validation

## Relationship to my F Street work

At F Street, I built a lead scoring system from scratch for hard money loan applications. That system used the same approach: logistic regression on engineered features, AUC validation, score bucketing into a 0-100 framework, and HubSpot deployment for sales prioritization. It achieved AUC 0.84 on 3,000+ loan applications. A separate segmentation analysis identified the top 20 percent of borrowers driving roughly 30 percent of total loan volume.

This project rebuilds the methodology on public data so the code and weights can be shared. The features differ (loan applications vs term deposit campaigns) but the modeling framework is the same.

## Tech stack

- Python 3.10+
- scikit-learn for modeling
- pandas and numpy for data handling
- matplotlib for visualization
- Streamlit for the interactive demo
