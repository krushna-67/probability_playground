# StatsLab — Interactive Probability & Statistics Playground

- **Live Application:** https://probabilityplayground-nc9lfqjnjpxfitonxqjcy4.streamlit.app/

**Explore Probability. Understand Statistics. Experiment with Data.**

StatsLab is an interactive educational platform for exploring probability and statistical concepts through live Monte Carlo simulations, dynamic visualizations, dataset analysis, and structured undergraduate-level **Teach Mode** walkthroughs.

---

## Why This Project Was Built

Students often memorize formulas—Bayes' theorem, standard errors, p-values, or $R^2$—without seeing *how* they behave when sample sizes change, base rates drop, or outliers appear. StatsLab was created as a teaching and proof-of-work platform for an undergraduate **Probability & Statistics Academic Assistant** role, uniting rigorous mathematical computation with interactive visual intuition and self-check assessments.

---

## Features

### 1. Module A: Probability Simulator (`pages/1_Probability_Simulator.py`)
- **Coin Toss Simulator:** Configurable from `1` to `100,000` tosses with experimental vs. theoretical comparison and live convergence trajectory toward $p$ (default `0.5`).
- **Dice Roll Simulator:** Configurable number of rolls and die sides with frequency table, expected counts, and interactive relative-frequency histogram.
- **Conditional Probability:** Interactive presets and custom sliders validating Fréchet probability bounds, contrasting $P(A \mid B)$ with independent events ($P(A \mid B) = P(A)$).
- **Bayes' Theorem:** Interactive prior $P(D)$, sensitivity $P(+ \mid D)$, and false positive rate $P(+ \mid \neg D)$ inputs with step-by-step LaTeX derivation, natural-frequency cohort breakdown per 1,000 individuals, and explicit medical testing assumptions.
- **Law of Large Numbers (LLN):** Multi-path dynamic convergence plots across Bernoulli, Fair Die, Exponential, and Uniform experiments.

### 2. Module B: Probability Distributions (`pages/2_Distributions.py`)
Interactive exploration for **Bernoulli**, **Binomial**, **Normal**, **Poisson**, and **Continuous Uniform** distributions:
- PMF / PDF and CDF toggle
- LaTeX formula and parameter explanations
- Exact expected value $E[X]$, variance $\text{Var}(X)$, and standard deviation $\sigma$
- Normal interval probability shading $P(a \le X \le b)$
- Real-world examples and quick-reference table

### 3. Module C: Central Limit Theorem Simulator (`pages/3_Central_Limit_Theorem.py`)
- Sample from **Exponential**, **Uniform**, **Bimodal Mixture**, **Poisson**, **Bernoulli**, or **Normal** populations.
- Configure sample size $n$ and number of samples $k$.
- Side-by-side comparison of the original population and the sampling distribution of $\bar{X}_n$ overlaid with the theoretical $\mathcal{N}(\mu, \sigma^2 / n)$ curve.
- Theoretical vs. observed mean, standard error ($\sigma / \sqrt{n}$), skewness, excess kurtosis, and Shapiro-Wilk normality check.
- 4-panel progression ($n = 2, 10, 30, 100$) showing how increasing sample size drives normality and reduces spread.

### 4. Module D: Statistical Analysis Lab (`pages/4_Statistical_Analysis.py`)
- **Descriptive Statistics & CSV Data Upload:** Mean, median, mode, range, sample & population variance/standard deviation, quartiles ($Q_1, Q_3$), IQR, missing-value summaries, histograms, and box plots.
- **Correlation & Covariance:** Pearson correlation heatmap, sample covariance matrix, pairwise scatter plots, and explanations of positive, negative, and zero linear correlation.
- **Confidence Intervals:** Distinguishes **known $\sigma$ ($z$-interval)** from **unknown $\sigma$ ($t$-interval)** with critical values, margins of error, and sampling curve visualization.
- **Hypothesis Testing:** One-sample $t$-test from summary stats or dataset columns, reporting $t$-statistic, degrees of freedom, $p$-value, rejection-region plot, decision at $\alpha$, and clear explanation of what a $p$-value does (and does *not*) mean.

### 5. Module E: Regression Playground (`pages/5_Regression.py`)
- Fit Ordinary Least Squares (OLS) simple linear regression on the bundled dataset, uploaded CSVs, or synthetic linear data.
- Displays slope ($\hat{\beta}_1$), intercept ($\hat{\beta}_0$), $R^2$, Pearson $r$, RMSE, $p$-value, 95% confidence band, residual diagnostic plots, plain-language interpretation, and a prediction calculator with extrapolation warnings.

### 6. Teach Mode (8-Part Framework)
Embedded across all core modules, every major concept includes:
1. Intuitive & theoretical explanation
2. Mathematical formula
3. Explanation of every variable
4. Worked numerical example
5. Guided interactive experiment
6. Common student mistakes
7. 3–5 practice questions
8. Instant answer checking with explanations

### 7. Interactive Quiz System (`pages/6_Quiz.py`)
- **36 curated multiple-choice questions** spanning Easy, Intermediate, and Advanced difficulty across all 6 course areas.
- Topic and difficulty filters, randomized order, topic-level score breakdown, full explanations, and retry support.

---

## Technology Stack

- **Python 3.11+**
- **Streamlit** (Multi-page web interface)
- **NumPy** (Vectorized simulations & numerical computation)
- **Pandas** (CSV ingestion & tabular analysis)
- **SciPy** (Exact distributions, hypothesis tests, OLS regression)
- **Plotly** (Interactive charts)
- **Pytest** (Automated mathematical & UI testing)

---

## Screenshots

> Add screenshots after deployment or local capture:
> - `docs/screenshots/landing_page.png` — *StatsLab Landing Page & Module Navigation*
> - `docs/screenshots/clt_simulator.png` — *Central Limit Theorem Simulator (Population vs. Sampling Distribution)*
> - `docs/screenshots/statistical_lab.png` — *Descriptive Statistics, Correlation Heatmap & Hypothesis Testing*
> - `docs/screenshots/quiz_system.png` — *Interactive Quiz & Score Breakdown*

---

## Project Structure

```text
probability_playground/
├── app.py                          # Landing page & quick navigation
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # Pytest configuration
├── README.md                       # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml                 # Light navy/blue theme configuration
├── data/
│   └── sample_dataset.csv          # Bundled 60-row student performance dataset
├── pages/
│   ├── 1_Probability_Simulator.py  # Module A: Coin, Dice, Conditional, Bayes, LLN
│   ├── 2_Distributions.py          # Module B: Bernoulli, Binomial, Normal, Poisson, Uniform
│   ├── 3_Central_Limit_Theorem.py  # Module C: CLT simulator & sample-size progression
│   ├── 4_Statistical_Analysis.py   # Module D: Descriptive stats, CSV lab, CI, t-test
│   ├── 5_Regression.py             # Module E: Simple linear regression & residuals
│   └── 6_Quiz.py                   # 36-question interactive quiz system
├── utils/
│   ├── __init__.py
│   ├── probability.py              # Coin, dice, conditional prob, Bayes, LLN math
│   ├── distributions.py            # Distribution evaluations & CLT simulator
│   ├── statistics.py               # Descriptive stats & correlation/covariance
│   ├── hypothesis_testing.py       # z/t confidence intervals & one-sample t-test
│   ├── regression.py               # OLS linear regression & synthetic generator
│   ├── visualizations.py           # Reusable Plotly chart builders
│   ├── ui.py                       # Navy/white/blue CSS theme & layout helpers
│   ├── teach_mode.py               # 8-part Teach Mode UI component
│   ├── teach_content.py            # Structured undergraduate Teach Mode lessons
│   └── quiz_data.py                # 36 verified MCQ questions & explanations
└── tests/
    ├── test_probability.py
    ├── test_distributions.py
    ├── test_statistics.py
    └── test_pages.py               # Streamlit AppTest page integration checks
```

---

## Installation & Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/krushna-67/probability_playground.git
cd probability_playground

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit application
streamlit run app.py
```

---

## Statistical Concepts Covered

- Relative frequency vs. theoretical probability & Law of Large Numbers
- Conditional probability, independence, and Fréchet probability bounds
- Bayes' Theorem, base-rate fallacy, sensitivity, and false positive rate
- Discrete & continuous random variables (Bernoulli, Binomial, Poisson, Normal, Uniform)
- Sampling distributions, standard error ($\sigma / \sqrt{n}$), and the Central Limit Theorem
- Measures of center & spread (mean, median, mode, variance $s^2$ vs. $\sigma^2$, IQR)
- Covariance, Pearson correlation $r$, and correlation vs. causation
- $z$-intervals vs. $t$-intervals, one-sample $t$-tests, and accurate $p$-value interpretation
- Ordinary Least Squares (OLS) simple linear regression, $R^2$, and residual diagnostics

---

## Testing Instructions

Run the complete test suite (unit tests + Streamlit page integration tests):

```bash
pytest -v
```

All 28 tests validate exact mathematical results, edge cases (empty inputs, missing CSV values, invalid probabilities/parameters, small sample sizes), and error-free rendering across `app.py` and all 6 pages.

---

## Live Deployment

- **GitHub Repository:** https://github.com/krushna-67/probability_playground
- **Live Application:** https://probabilityplayground-nc9lfqjnjpxfitonxqjcy4.streamlit.app/
