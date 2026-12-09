<p align="center">
  <img src="assets/breastai-banner.svg" alt="BreastAI — Intelligent Tumor Classification System. Academic research prototype." width="1100">
</p>

<p align="center">
  <img src="assets/badge-python.svg" alt="Python 3.11+" height="28">
  <img src="assets/badge-streamlit.svg" alt="Streamlit dashboard" height="28">
  <img src="assets/badge-plotly.svg" alt="Interactive Plotly charts" height="28">
  <img src="assets/badge-sklearn.svg" alt="scikit-learn models" height="28">
</p>

<p align="center">
  <a href="#dashboard">Dashboard</a> · <a href="#research-method">Research method</a> · <a href="#held-out-results">Results</a> · <a href="#run-locally">Run locally</a>
</p>

BreastAI compares supervised classifiers on the Wisconsin Diagnostic Breast Cancer dataset and evaluates how reducing the inputs from 30 to 10 affects logistic regression. The interactive dashboard explores cell-nucleus measurements, archived test results, and predictions from the saved model.

> **Academic research prototype.** This project is for education and research. The classifier score is not a clinical cancer probability and must not be used for diagnosis or medical decisions.

<p align="center">
  <img src="assets/stat-dataset.svg" alt="569 dataset samples" width="47%">
  <img src="assets/stat-accuracy.svg" alt="97.37% best held-out accuracy" width="47%">
  <img src="assets/stat-features.svg" alt="10 selected features" width="47%">
  <img src="assets/stat-reduction.svg" alt="66.67% feature reduction" width="47%">
</p>

![Section divider](assets/section-rule.svg)

## Dashboard

![BreastAI Overview showing four statistics, the class balance donut and held-out model accuracy](assets/dashboard-overview.png)

**Overview** · The 569-sample dataset contains 357 benign and 212 malignant examples. See the class balance and compare held-out accuracy from the landing page.

| Live Prediction | Model Performance |
| :--- | :--- |
| [![Live prediction with a recorded benign example and model score](assets/dashboard-prediction.png)](assets/dashboard-prediction.png) | [![Model comparison table, ROC curves and confusion matrix](assets/dashboard-performance.png)](assets/dashboard-performance.png) |
| Load a held-out benign or malignant example, edit measurements, and compare the output with the recorded class. | Compare accuracy, precision, recall, F1, ROC-AUC, and specificity. Inspect ROC curves and confusion matrices. |

**Dataset Analysis** includes class filters, a data table, distributions, scatter plots, and a correlation heatmap. **Proposed Method** compares full and reduced logistic regression and visualizes the ANOVA feature ranking. **About Project** contains the academic credits and technologies.

![Section divider](assets/section-rule.svg)

## Research method

![Workflow from dataset and stratified split through model fitting, validation threshold selection, and held-out evaluation](assets/research-workflow.svg)

The study used stratified training, validation, and test splits with random seed 42. The training pipeline selected ten features using ANOVA F-scores. Then it evaluated thresholds from 0.05 to 0.50 on the validation split, prioritizing precision among thresholds with at least 95% recall and preferring the higher threshold in a tie.

The selected threshold was **0.50**, equal to the default. Threshold optimization provided no additional improvement on the held-out test set.

![Section divider](assets/section-rule.svg)

## Held-out results

![Held-out accuracy for six fitted models and the reduced logistic threshold experiment](assets/model-accuracy.svg)

| Model or method | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 97.37% | 0.976 | 0.952 | 0.964 | 0.995 |
| Random forest | 95.61% | 0.974 | 0.905 | 0.938 | 0.997 |
| SVM | 97.37% | 0.976 | 0.952 | 0.964 | 0.994 |
| KNN | 94.74% | 0.974 | 0.881 | 0.925 | 0.982 |
| Decision tree | 90.35% | 0.897 | 0.833 | 0.864 | 0.889 |
| Reduced logistic | 96.49% | 0.975 | 0.929 | 0.951 | 0.997 |
| Reduced + threshold | 96.49% | 0.975 | 0.929 | 0.951 | 0.997 |

Precision, recall, and F1 treat Malignant as the positive class. The full logistic regression reached **97.37%** accuracy and the reduced model reached **96.49%** on the same 114 test examples. The last two rows use the same fitted classifier and threshold.

Sources: [test metrics](results/metrics.csv), [archived predictions](results/predictions.csv), and [training ANOVA scores](results/feature_scores.csv).

![Section divider](assets/section-rule.svg)

## Run locally

Use Python 3.11 or 3.12. In the extracted project directory, run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The dashboard loads the saved model and results. Running [`train.py`](train.py) reproduces the experiment and rewrites the dataset export, model, and results files. Only load trusted joblib files.

| File | Purpose |
| :--- | :--- |
| [`app.py`](app.py) | Interactive dashboard |
| [`app_original.py`](app_original.py) | Original Streamlit implementation |
| [`breast_cancer.csv`](breast_cancer.csv) and [`model.joblib`](model.joblib) | Archived dataset and fitted model |
| [`results/`](results/) | Recorded metrics, predictions, and evaluation figures |
| [`assets/`](assets/) | README graphics and dashboard screenshots |

![Section divider](assets/section-rule.svg)

## Academic credits

**Kardelen Yaren İlhan** · Student ID 230303922  
**Istanbul Arel University** · Computer Engineering · Special Project  
**Instructor** · Pınar Karadayı Ataş

[Academic Project Report](Academic_Project_Report.pdf) · [GitHub repository](https://github.com/Kardelenil/breast-tumor-classification)

**Dataset** · Wisconsin Diagnostic Breast Cancer, Wolberg et al., UCI (CC BY 4.0). The project uses the scikit-learn export with Malignant encoded as 1 and Benign as 0, with original identifiers omitted. [Dataset DOI](https://doi.org/10.24432/C5DW2B)
