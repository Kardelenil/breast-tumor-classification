# Breast Tumor Classification
Special Project — Kardelen Yaren İlhan, Istanbul Arel University.

Install: `python -m pip install -r requirements.txt`

Reproduce results: `python train.py`

Run research demo: `python -m streamlit run app.py`

Dataset: WDBC, Wolberg et al., UCI, https://doi.org/10.24432/C5DW2B (CC BY 4.0). Exported from scikit-learn with malignant=1, benign=0; original IDs omitted. Results are from a fixed stratified split (seed 42). This is an educational prototype, not a clinical tool. Only load trusted joblib files.

## Project files
- `train.py`: model training, evaluation and plots.
- `app.py`: Streamlit research demo.
- `results/`: recorded metrics, predictions and figures.
- `Academic_Project_Report.pdf`: final academic report.
