# 🛒 Online Shoppers Purchase Prediction

> **Will this website visitor buy something?** A machine-learning classification project that predicts purchase intention from e-commerce browsing sessions, comparing SVC, SVM and logistic regression with forward feature selection and recall-focused tuning.

Group project · RWTH Aachen University

---

## Why it matters

Only about **1 in 6 online sessions ends in a purchase**. If a shop can tell early which visitors are likely to buy, it can:
- **raise conversion**, by giving likely buyers a smoother experience
- **personalise**, with real-time offers and recommendations
- **spend its marketing budget better**, by focusing on visitors who are likely to convert

## Dataset

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (UCI Machine Learning Repository)

- **12,330 sessions × 18 features**, no missing values
- **Target:** `Revenue`, i.e. whether the session ended in a purchase (**15.5 % yes**, so the classes are imbalanced)
- **Features:** pages visited and time spent on administrative, informational and product pages; `BounceRates`, `ExitRates`, `PageValues`; `SpecialDay`, `Month`, `Weekend`; visitor type, browser, OS, region and traffic type

## Approach

1. **Data understanding:** data types, unique values, duplicates (125, kept because their category values differ) and missing values
2. **Exploratory analysis:** conversion rate, seasonality (traffic peaks in **May** and **November**), visitor types, correlation heatmap (bounce and exit rates correlate at 0.91), outlier check (outliers kept on purpose, since they may be real events)
3. **Pre-processing:** one-hot encoding of `Month` and `VisitorType`, scaling
4. **Modelling:** 3 algorithms × with or without **forward feature selection** × with or without **recall-focused tuning** = 12 models, validated with **K-fold cross-validation** and hyperparameter search
5. **Evaluation:** accuracy, recall, precision, F1 and ROC/AUC, then choosing an overall best model

We focused on **recall**: missing a real buyer costs more than flagging a non-buyer by mistake.

## Results

| Model | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| SVC, no feature selection | 87.0 % | 37.9 % | 73.4 % | 50.0 % |
| Logistic regression, no feature selection | 87.1 % | 37.0 % | 74.6 % | 49.4 % |
| SVM, no feature selection | 88.8 % | 53.8 % | 73.7 % | 62.2 % |
| 🏆 **SVM + feature selection + recall tuning** | **88.4 %** | **70.9 %** | 64.9 % | **67.7 %** |

The winning SVM **finds about 71 % of actual buyers**, almost **twice as many as logistic regression** (35–39 %). Accuracy stays the same and precision drops only slightly.

### What drives a purchase
- **PageValues** is by far the strongest predictor. Visitors who reach high-value pages are much more likely to buy.
- **Time on product pages** (`ProductRelated`, `ProductRelated_Duration`) raises purchase likelihood.
- **High exit and bounce rates** lower it.
- **Seasonality:** sessions in **November** (pre-holiday shopping) and **May** stand out.

## Repository structure

```
online-shoppers-purchase-prediction/
├── data/
│   └── online_shoppers_intention.csv              # UCI dataset
├── notebooks/
│   └── online_shoppers_purchase_prediction.ipynb  # full analysis and modelling
├── requirements.txt
└── README.md
```

## Run it

```bash
git clone https://github.com/subhikshapraburam/online-shoppers-purchase-prediction.git
cd online-shoppers-purchase-prediction
pip install -r requirements.txt
jupyter notebook notebooks/online_shoppers_purchase_prediction.ipynb
```

⏱️ The full notebook takes about **10–13 minutes** to run, because of the hyperparameter search. Interactive Plotly charts show when you open the notebook in Jupyter, not on GitHub.

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (SVC, SVM, logistic regression, pipelines, forward feature selection, GridSearchCV) · `matplotlib` · `seaborn` · `Plotly`

## Team

- Subhiksha Arcot Praburam: *[your role, e.g. EDA, SVM modelling & evaluation]*
- Abishai Srinivasan
- Gurusaran Sivakumar
- Keerthana Karunanithi

## Data citation

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31, 6893–6908. Dataset: UCI Machine Learning Repository.
