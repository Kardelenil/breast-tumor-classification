"""Presentation dashboard for the archived BreastAI study."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent
BENIGN, MALIGNANT = "#6fa891", "#9b4b7d"
CLASS_COLORS = {"Benign": BENIGN, "Malignant": MALIGNANT}
METRICS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-score", "auc": "ROC-AUC", "specificity": "Specificity",
}
PROPOSED = "Reduced + threshold"
REDUCED = "Reduced logistic"
BASELINE = "Logistic regression"
PAGES = {
    "Overview": "space_dashboard", "Dataset Analysis": "dataset",
    "Live Prediction": "science", "Model Performance": "monitoring",
    "Proposed Method": "account_tree", "About Project": "school",
}

st.set_page_config(page_title="BreastAI | Research Dashboard", page_icon="✚", layout="wide")


@st.cache_data
def load_data():
    data = pd.read_csv(ROOT / "breast_cancer.csv")
    data["Class"] = data["malignant"].map({0: "Benign", 1: "Malignant"})
    results = ROOT / "results"
    metrics = pd.read_csv(results / "metrics.csv").set_index("model")
    scores = pd.read_csv(results / "feature_scores.csv", index_col=0).iloc[:, 0]
    return data, metrics, pd.read_csv(results / "predictions.csv"), scores


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


def hero(title, description):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">BreastAI · Academic research prototype</div>'
        f'<h1>{title}</h1><p>{description}</p></div>', unsafe_allow_html=True
    )


def chart(fig, height=330):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=20, r=20, t=22, b=18),
        font=dict(color="#39293c", family="Arial"), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend=dict(title_text=""),
        colorway=[MALIGNANT, BENIGN, "#8259a0", "#cb7794", "#587b98", "#a67854"],
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def metric_table(frame):
    display = frame[list(METRICS)].rename(columns=METRICS)
    st.dataframe(
        display.style.format({name: "{:.1%}" if key == "accuracy" else "{:.3f}"
                              for key, name in METRICS.items()}),
        width="stretch",
    )


def overview(data, metrics, predictions):
    hero("Intelligent Tumor<br>Classification System",
         "Explore breast tumor measurements, compare six supervised classifiers, "
         "and examine a compact ten-feature logistic regression model.")
    classes = data["Class"].value_counts()
    for column, label, value in zip(
        st.columns(4),
        ["Dataset samples", "Benign samples", "Malignant samples", "Held-out test samples"],
        [len(data), classes["Benign"], classes["Malignant"], len(predictions)],
    ):
        column.metric(label, value)
    left, right = st.columns([1, 1.65])
    with left.container(border=True):
        st.subheader("Class balance")
        chart(px.pie(names=classes.index, values=classes.values, hole=.68,
                     color=classes.index, color_discrete_map=CLASS_COLORS), 290)
    with right.container(border=True):
        st.subheader("Held-out accuracy")
        fig = px.bar(
            metrics.drop(index=PROPOSED).reset_index(), x="accuracy", y="model",
            orientation="h", text_auto=".1%", color_discrete_sequence=[MALIGNANT],
        )
        fig.update_traces(textposition="inside")
        fig.update_xaxes(range=[0, 1], tickformat=".0%", title=None)
        fig.update_yaxes(title=None, autorange="reversed")
        chart(fig, 290)
    st.subheader("Research workflow")
    st.markdown(
        '<div class="flow"><div><b>Dataset</b><small>Wisconsin diagnostic measurements</small></div>'
        '<div><b>Split</b><small>Stratified train, validation and test</small></div>'
        '<div><b>Train</b><small>Six models and ANOVA feature selection</small></div>'
        '<div><b>Evaluate</b><small>Validation threshold and held-out metrics</small></div></div>',
        unsafe_allow_html=True,
    )


def dataset_analysis(data):
    hero("Dataset Analysis", "Explore class balance and relationships across 30 numeric measurements.")
    features = data.columns.drop(["malignant", "Class"])
    classes = st.multiselect("Filter records by class", list(CLASS_COLORS), default=list(CLASS_COLORS))
    filtered = data[data["Class"].isin(classes)]
    st.dataframe(filtered[["Class", *features]], width="stretch", height=260)
    if filtered.empty:
        st.info("Select a class to display the records and comparisons.")
        return
    left, right = st.columns(2)
    with left.container(border=True):
        st.subheader("Feature distribution")
        feature = st.selectbox("Measurement", features)
        chart(px.histogram(filtered, x=feature, color="Class", opacity=.70, barmode="overlay",
                           color_discrete_map=CLASS_COLORS))
    with right.container(border=True):
        st.subheader("Class comparison")
        chart(px.box(filtered, x="Class", y=feature, color="Class", points="outliers",
                     color_discrete_map=CLASS_COLORS), 398)
    with st.container(border=True):
        st.subheader("Feature relationships")
        left, right = st.columns(2)
        x = left.selectbox("Horizontal axis", features)
        y = right.selectbox("Vertical axis", features, index=1)
        chart(px.scatter(filtered, x=x, y=y, color="Class", hover_name=filtered.index,
                         color_discrete_map=CLASS_COLORS))
    with st.container(border=True):
        st.subheader("Pearson correlation")
        chart(px.imshow(filtered[features].corr(), zmin=-1, zmax=1, aspect="auto",
                        color_continuous_scale=[BENIGN, "#fbf7fa", MALIGNANT]), 650)


def select_prediction_row(row):
    st.session_state["prediction_row"] = int(row)
    st.session_state.pop("prediction_result", None)
    for feature in load_model()[2]:
        st.session_state.pop(f"measurement_{feature}", None)


def live_prediction(data, predictions):
    model, threshold, features = load_model()
    selected = set(np.asarray(features)[model.named_steps["selectkbest"].get_support()])
    hero("Live Prediction", "Load a held-out dataset example or edit its measurements to explore the saved model.")
    test_rows = predictions["row"].tolist()
    examples = {}
    for label, value in [("Benign", 0), ("Malignant", 1)]:
        group = predictions[predictions["actual"] == value]
        correct = group[(group[PROPOSED] >= threshold) == bool(value)]
        examples[label] = (correct if not correct.empty else group)["row"].iloc[0]
    if "prediction_row" not in st.session_state:
        select_prediction_row(examples["Benign"])
    left, right = st.columns(2)
    for column, label in zip((left, right), examples):
        column.button(f"Load {label} example", on_click=select_prediction_row,
                      args=(examples[label],), width="stretch")
    row = st.selectbox(
        "Held-out dataset example", test_rows, key="prediction_row",
        format_func=lambda index: f"Row {index} · {data.loc[index, 'Class']}",
        on_change=lambda: select_prediction_row(st.session_state["prediction_row"]),
    )
    source = data.loc[row]
    values = {}
    with st.form("measurements"):
        st.caption("✦ marks the ten inputs used by the classifier. The other fields are retained for inspection.")
        for column, heading, group in zip(st.columns(3), ["Mean", "Standard error", "Worst"], np.array_split(features, 3)):
            with column:
                st.subheader(heading)
                for feature in group:
                    values[feature] = st.number_input(
                        feature.capitalize() + (" ✦" if feature in selected else ""),
                        value=float(source[feature]), format="%.6f",
                        key=f"measurement_{feature}",
                    )
        submitted = st.form_submit_button("Classify sample", type="primary")
    if submitted:
        sample = pd.DataFrame([values], columns=features)
        if not np.isfinite(sample.to_numpy()).all():
            st.session_state.pop("prediction_result", None)
            st.error("Enter a finite value for every measurement.")
            return
        score = float(model.predict_proba(sample)[0, 1])
        edited = any(not np.isclose(values[name], source[name], rtol=0, atol=5e-7) for name in features)
        st.session_state["prediction_result"] = (row, score, edited)
    result = st.session_state.get("prediction_result")
    if result and result[0] == row:
        _, score, edited = result
        label = "Malignant" if score >= threshold else "Benign"
        actual = source["Class"]
        st.markdown(f'<div class="result {label.lower()}">Predicted class<strong>{label}</strong></div>',
                    unsafe_allow_html=True)
        st.progress(score, text=f"Malignant-class model score · {score:.3f}    |    Decision threshold · {threshold:.2f}")
        st.caption("The score is a classifier output for this research demo. It does not estimate clinical cancer probability.")
        if edited:
            st.info(f"Original dataset class: {actual}. The edited measurements have no verified reference class.")
        else:
            outcome = "Match" if actual == label else "Mismatch"
            st.write(f"**Recorded class** · {actual}   |   **Prediction** · {label}   |   **{outcome}**")


def model_performance(metrics, predictions):
    hero("Model Performance", "Compare the six fitted models on the archived held-out test split.")
    comparison = metrics.drop(index=PROPOSED)
    metric_table(comparison)
    st.caption("Precision, recall and F1 use Malignant as the positive class. Source: results/metrics.csv.")
    roc_panel, matrix_panel = st.columns([1.35, 1])
    with roc_panel.container(border=True):
        st.subheader("ROC curves")
        fig = go.Figure()
        for name in comparison.index:
            fpr, tpr, _ = roc_curve(predictions["actual"], predictions[name])
            fig.add_scatter(x=fpr, y=tpr, mode="lines",
                            name=f"{name} ({comparison.at[name, 'auc']:.3f})")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                        line=dict(color="#958697", dash="dash"))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate",
                          legend=dict(orientation="h", y=-.25))
        chart(fig, 435)
    with matrix_panel.container(border=True):
        st.subheader("Confusion matrix")
        name = st.selectbox("Model or threshold experiment", metrics.index)
        m = metrics.loc[name]
        fig = px.imshow(
            [[int(m.tn), int(m.fp)], [int(m.fn), int(m.tp)]], text_auto=True, aspect="auto",
            x=list(CLASS_COLORS), y=list(CLASS_COLORS), labels=dict(x="Predicted", y="Recorded"),
            color_continuous_scale=["#f9ecf4", MALIGNANT],
        )
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 300)
        st.caption(f"Decision threshold · {m.threshold:.2f}")
    st.caption("ROC curves use archived scores from results/predictions.csv. The threshold experiment shares "
               "the reduced logistic regression scores and therefore the same ROC curve.")


def proposed_method(metrics, scores):
    model, threshold, features = load_model()
    selected_names = np.asarray(features)[model.named_steps["selectkbest"].get_support()]
    full, reduced = len(features), len(selected_names)
    hero("Proposed Method", "A compact logistic regression model using the ten highest-ranked measurements.")
    for column, label, value in zip(st.columns(3), ["Baseline features", "Selected features", "Feature reduction"],
                                    [full, reduced, f"{(full - reduced) / full:.2%}"]):
        column.metric(label, value)
    st.subheader("Full vs. reduced model")
    metric_table(metrics.loc[[BASELINE, REDUCED, PROPOSED]])
    with st.container(border=True):
        st.subheader("Feature importance")
        st.caption("Training ANOVA F-scores measure univariate separation between classes.")
        show_all = st.toggle("Show all 30 features")
        ranking = scores.sort_values().rename("ANOVA F-score").rename_axis("Feature").reset_index()
        ranking["Selection"] = np.where(ranking["Feature"].isin(selected_names), "Selected", "Other")
        if not show_all:
            ranking = ranking[ranking["Selection"] == "Selected"]
        fig = px.bar(ranking, x="ANOVA F-score", y="Feature", color="Selection", orientation="h",
                     color_discrete_map={"Selected": MALIGNANT, "Other": "#b9d9c8"})
        fig.update_yaxes(categoryorder="array", categoryarray=ranking["Feature"].tolist())
        chart(fig, 750 if show_all else 375)
    with st.container(border=True):
        st.subheader("Decision threshold optimization")
        st.write("The training script evaluated thresholds from 0.05 to 0.50 on the validation split. "
                 "Among candidates with at least 95% recall, it prioritized precision and broke ties "
                 "in favor of the higher threshold.")
        st.info(f"The selected threshold was {threshold:.2f}, equal to the default "
                f"{metrics.at[REDUCED, 'threshold']:.2f}. Threshold optimization provided no additional "
                "improvement on the held-out test split.")


def about_project():
    hero("About Project", "BreastAI – Intelligent Tumor Classification System")
    left, right = st.columns([1.2, 1])
    with left.container(border=True):
        st.subheader("Academic project")
        st.markdown("""
**Student** · Kardelen Yaren İlhan  
**Student ID** · 230303922  
**University** · Istanbul Arel University  
**Department** · Computer Engineering  
**Course** · Special Project  
**Instructor** · Pınar Karadayı Ataş
""")
    with right.container(border=True):
        st.subheader("Technology")
        st.write("Python, Streamlit, Plotly, pandas, NumPy, scikit-learn, joblib and Matplotlib.")
        st.link_button("View GitHub repository", "https://github.com/Kardelenil/breast-tumor-classification")


def main():
    st.markdown(f"<style>{(ROOT / 'dashboard.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    data, metrics, predictions, scores = load_data()
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-icon" aria-hidden="true">✚</span>'
                    '<strong>BreastAI</strong></div>', unsafe_allow_html=True)
        page = st.radio("Research dashboard sections", list(PAGES), label_visibility="collapsed",
                        format_func=lambda name: f":material/{PAGES[name]}: {name}")
        st.markdown('<div class="side-note">Academic research prototype<br>For education and research only. '
                    'Not for clinical diagnosis or medical decisions.</div>', unsafe_allow_html=True)
        archive = ROOT / "static" / "BreastAI.zip"
        if archive.is_file():
            st.download_button("Download project ZIP", archive.read_bytes(),
                               file_name=archive.name, mime="application/zip")
    pages = {
        "Overview": (overview, (data, metrics, predictions)),
        "Dataset Analysis": (dataset_analysis, (data,)),
        "Live Prediction": (live_prediction, (data, predictions)),
        "Model Performance": (model_performance, (metrics, predictions)),
        "Proposed Method": (proposed_method, (metrics, scores)),
        "About Project": (about_project, ()),
    }
    render, arguments = pages[page]
    render(*arguments)


if __name__ == "__main__":
    main()
