# Modeling Customer Engagement Patterns Using Social Media Sentiment and Network Structures

---

## Project Documentation

**Course Project Report**  
**Date:** December 2025

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Introduction](#introduction)
3. [Theoretical Framework](#theoretical-framework)
4. [Methodology](#methodology)
5. [Technical Implementation](#technical-implementation)
6. [Results & Findings](#results--findings)
7. [Project Structure](#project-structure)
8. [How to Run](#how-to-run)
9. [Conclusion](#conclusion)
10. [References](#references)

---

## Executive Summary

This project investigates consumer purchase behavior on social media platforms by integrating psychological theory with machine learning. The study employs the **Theory of Planned Behavior (TPB)** as a theoretical foundation and applies eight machine learning algorithms to predict purchase intentions. Additionally, **Explainable AI (XAI)** techniques are utilized to provide interpretable insights into the factors influencing consumer decisions.

**Key Objectives:**
- Predict consumer purchase behavior using psychological factors
- Compare multiple machine learning algorithms for optimal prediction
- Identify the most influential factors driving online purchases
- Provide actionable insights through explainable AI

---

## Introduction

### Background

Social media has transformed how consumers discover, evaluate, and purchase products. Understanding the psychological and behavioral patterns that drive these purchasing decisions is crucial for businesses and researchers alike. This project bridges the gap between behavioral psychology and data science by applying machine learning to predict consumer behavior.

### Problem Statement

Traditional marketing approaches often fail to capture the complex interplay of psychological factors that influence online purchasing decisions. This project addresses the following research questions:

1. Can psychological factors from the Theory of Planned Behavior effectively predict purchase behavior?
2. Which combination of TPB factors provides the most accurate predictions?
3. What specific features most strongly influence individual purchasing decisions?

### Scope

This project focuses on:
- Survey-based data collection of consumer attitudes and behaviors
- Application of supervised machine learning classification algorithms
- Explainability analysis using LIME (Local Interpretable Model-agnostic Explanations)

---

## Theoretical Framework

### Theory of Planned Behavior (TPB)

The Theory of Planned Behavior, developed by Icek Ajzen, posits that human behavior is guided by three core factors:

#### 1. Attitude Toward the Behavior (ATTD)
The individual's positive or negative evaluation of performing the behavior.
- *Example:* "I believe purchasing products through social media is convenient and trustworthy."

#### 2. Subjective Norms (SN)
The perceived social pressure to perform or not perform the behavior.
- *Example:* "My friends and family encourage me to shop online."

#### 3. Perceived Behavioral Control (PBC)
The perceived ease or difficulty of performing the behavior.
- *Example:* "I have the financial resources and technical skills to shop online."

### Application to This Project

```
┌─────────────────────────────────────────────────────────────────┐
│                    THEORY OF PLANNED BEHAVIOR                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────┐                                              │
│   │   Attitude   │───────────────┐                              │
│   │    (ATTD)    │               │                              │
│   └──────────────┘               │                              │
│                                  ▼                              │
│   ┌──────────────┐        ┌─────────────┐     ┌──────────────┐ │
│   │    Social    │───────▶│  Behavioral │────▶│   Purchase   │ │
│   │    Norms     │        │  Intention  │     │   Behavior   │ │
│   │     (SN)     │        └─────────────┘     └──────────────┘ │
│   └──────────────┘               ▲                              │
│                                  │                              │
│   ┌──────────────┐               │                              │
│   │  Perceived   │───────────────┘                              │
│   │   Control    │                                              │
│   │    (PBC)     │                                              │
│   └──────────────┘                                              │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Methodology

### Data Source

The project utilizes a publicly available survey dataset:
- **Source:** Mendeley Data Repository
- **DOI:** 10.17632/nzy5528nst.1
- **Description:** Survey responses measuring TPB constructs and purchase behavior on social media

### Machine Learning Algorithms

Eight classification algorithms were implemented and compared:

| Algorithm | Type | Description |
|-----------|------|-------------|
| Logistic Regression | Linear | Baseline probabilistic classifier |
| Decision Tree | Tree-based | Rule-based classification |
| Random Forest | Ensemble | Multiple decision trees with bagging |
| K-Nearest Neighbors | Instance-based | Distance-based classification |
| Naive Bayes | Probabilistic | Bayesian probability estimation |
| Support Vector Machine | Kernel-based | Hyperplane separation |
| Gradient Boosting | Ensemble | Sequential error correction |
| AdaBoost | Ensemble | Adaptive boosting |

### Experimental Design

Seven factor combinations were tested to determine optimal prediction:

| Experiment | Factors Used |
|------------|--------------|
| 1 | Attitude only |
| 2 | Social Norms only |
| 3 | Perceived Behavioral Control only |
| 4 | Attitude + Social Norms |
| 5 | Attitude + PBC |
| 6 | Social Norms + PBC |
| 7 | All factors (ATTD + SN + PBC) |

### Evaluation Metrics

- **Accuracy:** Overall correct predictions
- **Precision:** True positive rate among predicted positives
- **Recall:** True positive rate among actual positives
- **F1-Score:** Harmonic mean of precision and recall
- **ROC-AUC:** Area under the receiver operating characteristic curve

---

## Technical Implementation

### Dependencies

```
Python >= 3.7
scikit-learn == 1.3.1
pandas
numpy
matplotlib
lime == 0.2.0.1
scikit-plot
```

### Key Components

#### 1. Data Preprocessing
- Loading and cleaning survey data
- Feature encoding and normalization
- Train-test split (typically 80-20)

#### 2. Model Training
- Implementation of all eight ML algorithms
- Cross-validation for robust evaluation
- Hyperparameter optimization using GridSearchCV

#### 3. Model Evaluation
- Generation of confusion matrices
- ROC and Precision-Recall curves
- Learning curve analysis

#### 4. Explainability Analysis
- LIME implementation for local explanations
- Feature importance visualization
- Case-by-case prediction interpretation

---

## Results & Findings

### Model Performance

The experiments revealed comparative performance across all algorithms:

- **Ensemble methods** (Random Forest, Gradient Boosting) generally outperformed single classifiers
- **All three TPB factors combined** provided the most comprehensive predictive power
- **Hyperparameter tuning** significantly improved model accuracy

### Key Insights from XAI

LIME analysis revealed:
- **Attitude** consistently emerged as a strong predictor
- **Social Norms** showed context-dependent influence
- **Perceived Control** was particularly important for first-time online shoppers

### Visualizations Generated

| Visualization | Purpose |
|---------------|---------|
| Confusion Matrix | Classification accuracy breakdown |
| ROC Curves | Threshold-independent performance |
| Precision-Recall Curves | Performance on imbalanced classes |
| Learning Curves | Training convergence analysis |
| Radar Plots | Multi-metric comparison |
| LIME Plots | Individual prediction explanation |

---

## Project Structure

```
Purchase_Behavior_TPB/
│
├── Predicting PB on TPB factors combinations/
│   ├── PB on ATTD.ipynb           # Attitude only
│   ├── PB on SN.ipynb             # Social Norms only
│   ├── PB on PBC.ipynb            # Perceived Control only
│   ├── PB on SN _ ATTD.ipynb      # SN + Attitude
│   ├── PB on PBC _ ATTD.ipynb     # PBC + Attitude
│   ├── PB on SN _ PBC.ipynb       # SN + PBC
│   └── PB on ATTD _SN _ PBC.ipynb # All factors
│
├── Data Visualization/
│   ├── Data Visualization.ipynb   # EDA & data exploration
│   └── Result Visualization.ipynb # Results plotting
│
├── Hyperparameter tuning/
│   └── Hyper_Parameter_Optimization.ipynb
│
├── XAI/
│   └── XAI_LIME.ipynb             # Explainable AI analysis
│
├── Figures/                        # All generated visualizations
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## How to Run

### Step 1: Setup Environment

```bash
# Clone or download the project
cd Purchase_Behavior_TPB

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Obtain Dataset

Download the dataset from:
https://data.mendeley.com/datasets/nzy5528nst/1

### Step 3: Run Notebooks

```bash
# Start Jupyter
jupyter notebook

# Open any notebook and update the dataset path
# Run cells sequentially
```

### Step 4: View Results

Generated figures will be saved in the `Figures/` directory.

---

## Conclusion

This project successfully demonstrates the integration of psychological theory with machine learning for predicting consumer purchase behavior. Key contributions include:

1. **Validated TPB Framework:** Confirmed that TPB factors are effective predictors of purchase behavior on social media
2. **Comprehensive ML Comparison:** Identified optimal algorithms for this prediction task
3. **Actionable Insights:** Used XAI to provide interpretable, actionable recommendations
4. **Reproducible Research:** Complete codebase with documentation for replication

### Future Work

- Integration of real-time social media sentiment analysis
- Network structure analysis for influence propagation
- Deep learning approaches for feature extraction
- Cross-platform behavioral comparison

---

## References

1. Ajzen, I. (1991). The theory of planned behavior. *Organizational Behavior and Human Decision Processes*, 50(2), 179-211.

2. Dataset: "The Influence of Theory of Planned Behaviour on Purchase Behaviour on Social Media"
   - DOI: 10.17632/nzy5528nst.1
   - Paper: https://www.sciencedirect.com/science/article/pii/S2352340922004413

3. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. *Proceedings of the 22nd ACM SIGKDD*.

---

**End of Documentation**
