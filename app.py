import streamlit as st
import pandas as pd
import numpy as np

from feature_builder import FeatureBuilder
from ml_model import MLModel
from optimizer import Optimizer

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)

st.set_page_config(
    page_title="Tennis AI Analyst 2.0",
    page_icon="🎾",
    layout="wide"
)


@st.cache_data
def load_data():

    frames = []

    for year in range(2019, 2026):

        df = pd.read_csv(
            f"atp_matches_{year}.csv"
        )

        df["year"] = year
        frames.append(df)

    data = pd.concat(
        frames, ignore_index=True
    )

    data["date"] = pd.to_datetime(
        data["tourney_date"].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

    data = data.dropna(
        subset=[
            "date",
            "winner_name",
            "loser_name"
        ]
    )

    if "score" in data.columns:

        data = data[
            ~data["score"].astype(str).str.contains(
                r"W/O|WALKOVER",
                case=False,
                regex=True
            )
        ]

    data["surface"] = (
        data["surface"].fillna("Unknown")
    )

    data["available"] = (
        data["date"] + pd.Timedelta(days=21)
    )

    return data.sort_values(
        "date", kind="stable"
    )


@st.cache_data
def build_features(data):

    builder = FeatureBuilder()

    return builder.build(data)


@st.cache_resource
def train_models(train, features):

    model = MLModel()

    model.train(train, features)

    return model

@st.cache_resource
def optimize_models(dataset, train, features):

    optimizer = Optimizer()

    optimization_results = optimizer.optimize(
        dataset, features
    )

    optimizer.refit(train)

    return optimizer, optimization_results
def evaluate_predictions(name, y, p):

    y = np.asarray(y)
    p = np.asarray(p)

    p = np.clip(
        p, 0.000001, 0.999999
    )

    correct = np.where(
        p == 0.5,
        0.5,
        ((p > 0.5).astype(int) == y)
        .astype(float)
    )

    return {
        "Model": name,
        "Zapasy": len(y),
        "Uspesnost (%)": correct.mean() * 100,
        "Brier": brier_score_loss(y, p),
        "Log Loss": log_loss(
            y, p, labels=[0, 1]
        ),
        "ROC AUC": roc_auc_score(y, p)
    }


st.title("🎾 Tennis AI Analyst 2.0")

st.caption(
    "Machine Learning | Trénink 2020–2024 "
    "| Vývojový test 2025"
)

try:

    with st.spinner(
        "Načítám historická tenisová data..."
    ):

        data = load_data()

    with st.spinner(
        "Vytvářím statistické profily hráčů..."
    ):

        dataset = build_features(data)

    cutoff = pd.Timestamp("2025-01-01")

    train = dataset[
        (dataset["year"] < 2025)
        & (
            dataset["date"]
            + pd.Timedelta(days=21)
            < cutoff
        )
    ].copy()

    test = dataset[
        dataset["year"] == 2025
    ].copy()

    features = [
        col for col in dataset.columns
        if col.startswith("diff_")
        or col.startswith("surface_")
        or col in [
            "best_of",
            "elo_probability"
        ]
    ]

    features = [
        col for col in features
        if train[col].notna().any()
    ]

    if train.empty or test.empty:
        st.error("Chybí tréninková nebo testovací data.")
        st.stop()

    st.subheader("1. Připravená data")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Tréninkové zápasy",
        len(train)
    )

    c2.metric(
        "Testovací zápasy",
        len(test)
    )

    c3.metric(
        "Analytické parametry",
        len(features)
    )

    with st.spinner(
        "Trénuji tři modely strojového učení..."
    ):

        model = train_models(
            train, features
        )

    st.success("Trénování bylo dokončeno.")

    y = test["target"].astype(int)

    predictions = model.predict(test)

    predictions["Elo 1.2"] = (
        test["elo_probability"].to_numpy()
    )

    rows = []

    for name, probabilities in predictions.items():

        rows.append(
            evaluate_predictions(
                name, y, probabilities
            )
        )

    results = pd.DataFrame(rows)

    results = results.sort_values("Brier")

    st.subheader("2. Porovnání modelů")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    best = results.iloc[0]

    baseline = results[
        results["Model"] == "Elo 1.2"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Nejlepší model",
        best["Model"]
    )

    c2.metric(
        "Úspěšnost",
        f"{best['Uspesnost (%)']:.2f} %"
    )

    c3.metric(
        "Brier Score",
        f"{best['Brier']:.4f}",
        f"{best['Brier'] - baseline['Brier']:+.4f}",
        delta_color="inverse"
    )

    st.bar_chart(
        results.set_index("Model")[
            "Uspesnost (%)"
        ]
    )

    best_probabilities = predictions[
        best["Model"]
    ]

    st.subheader("3. Porovnání s žebříčkem ATP")

    valid = test["diff_log_rank"].notna().to_numpy()

    if valid.any():

        rank_diff = test[
            "diff_log_rank"
        ].to_numpy()[valid]

        actual = y.to_numpy()[valid]

        rank_correct = np.where(
            rank_diff == 0,
            0.5,
            (
                (rank_diff < 0).astype(int)
                == actual
            ).astype(float)
        )

        p = best_probabilities[valid]

        model_correct = np.where(
            p == 0.5,
            0.5,
            (
                (p > 0.5).astype(int)
                == actual
            ).astype(float)
        )

        atp_accuracy = rank_correct.mean() * 100

        model_accuracy = model_correct.mean() * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Náš model",
            f"{model_accuracy:.2f} %"
        )

        c2.metric(
            "Žebříček ATP",
            f"{atp_accuracy:.2f} %"
        )

        c3.metric(
            "Rozdíl proti ATP",
            f"{model_accuracy-atp_accuracy:+.2f} p. b."
        )

    st.subheader("4. Kalibrace pravděpodobností")

    calibration = pd.DataFrame({
        "Predikce": best_probabilities,
        "Skutečnost": y.to_numpy()
    })

    calibration["Interval"] = pd.cut(
        calibration["Predikce"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True
    )

    calibration_summary = calibration.groupby(
        "Interval", observed=True
    ).agg(
        Zapasy=("Skutečnost", "size"),
        Predikce=("Predikce", "mean"),
        Skutecnost=("Skutečnost", "mean")
    ).reset_index()

    calibration_summary["Interval"] = (
        calibration_summary["Interval"].astype(str)
    )

    calibration_summary["Predikce"] *= 100
    calibration_summary["Skutecnost"] *= 100

    st.dataframe(
        calibration_summary.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.line_chart(
        calibration_summary.set_index(
            "Predikce"
        )["Skutecnost"]
    )

    st.subheader("5. Kvalita vstupních dat")

    quality = pd.DataFrame({
        "Parametr": features,
        "Dostupnost trénink (%)": [
            train[col].notna().mean() * 100
            for col in features
        ],
        "Dostupnost test (%)": [
            test[col].notna().mean() * 100
            for col in features
        ]
    })

    st.dataframe(
        quality.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("6. Detail predikcí")

    detail = test[
        [
            "date",
            "player_a",
            "player_b",
            "surface",
            "target"
        ]
    ].copy()

    detail["Skutecny vitez"] = np.where(
        detail["target"] == 1,
        detail["player_a"],
        detail["player_b"]
    )

    for name, probabilities in predictions.items():

        detail[name + " P(A) (%)"] = (
            probabilities * 100
        )

    detail["P(A) (%)"] = (
        best_probabilities * 100
    )

    detail["P(B) (%)"] = (
        (1 - best_probabilities) * 100
    )

    st.dataframe(
        detail.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Stáhnout predikce 2025",
        detail.to_csv(index=False).encode("utf-8"),
        "tennis_ai_predictions_2025.csv",
        "text/csv"
    )

    st.info(
        "Rok 2025 používáme k vývoji modelu. "
        "Nezávislé ověření provedeme na roce 2026. "
        "Ziskovost bez historických kurzů nehodnotíme."
    )
    st.divider()

    st.header("7. Automaticka optimalizace 2.1")

    with st.spinner(
        "Testuji 35 variant modelu..."
    ):

        optimizer, optimization_results = (
            optimize_models(
                dataset, train, features
            )
        )

    st.success("Optimalizace dokoncena.")

    st.subheader("Vysledky optimalizace 2024")

    st.dataframe(
        optimization_results.round(4),
        hide_index=True,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Nejlepsi kombinace",
        optimization_results.iloc[0]["Kombinace"]
    )

    c2.metric(
        "Optimalni C",
        optimizer.best_c
    )

    c3.metric(
        "Pocet parametru",
        len(optimizer.best_features)
    )

    st.subheader("Vybrane parametry")

    st.dataframe(
        pd.DataFrame({
            "Parametr": optimizer.best_features
        }),
        hide_index=True,
        use_container_width=True
    )

    optimized_p = optimizer.predict(test)

    optimized_result = evaluate_predictions(
        "Optimized Logistic 2.1",
        y,
        optimized_p
    )

    ensemble_p = np.mean(
        [
            predictions["Logistic Regression"],
            predictions["Random Forest"],
            predictions["Gradient Boosting"]
        ],
        axis=0
    )

    ensemble_result = evaluate_predictions(
        "Ensemble 2.1",
        y,
        ensemble_p
    )

    final_results = pd.concat(
        [
            results,
            pd.DataFrame([
                optimized_result,
                ensemble_result
            ])
        ],
        ignore_index=True
    ).sort_values("Brier")

    st.subheader("8. Finalni porovnani modelu 2025")

    st.dataframe(
        final_results.round(4),
        hide_index=True,
        use_container_width=True
    )

    final_best = final_results.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Nejlepsi model",
        final_best["Model"]
    )

    c2.metric(
        "Uspesnost",
        f"{final_best['Uspesnost (%)']:.2f} %"
    )

    c3.metric(
        "Brier Score",
        f"{final_best['Brier']:.4f}",
        f"{final_best['Brier'] - 0.2171:+.4f}",
        delta_color="inverse"
    )

    st.bar_chart(
        final_results.set_index("Model")[
            "Uspesnost (%)"
        ]
    )

    st.subheader("9. Prinos optimalizace")

    st.metric(
        "Zmena Brier Score proti verzi 2.0",
        f"{optimized_result['Brier'] - 0.2171:+.4f}"
    )

    st.metric(
        "Zmena uspesnosti v procentnich bodech",
        f"{optimized_result['Uspesnost (%)'] - 64.4079:+.2f}"
    )
except Exception as e:

    st.error(f"Chyba: {e}")
    st.exception(e)
