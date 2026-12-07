import streamlit as st
import pandas as pd
import numpy as np

from feature_builder import FeatureBuilder
from ml_model import MLModel
from optimizer import Optimizer
from backtest import Backtest

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score
)

st.set_page_config(
    page_title="Tennis AI Analyst 3.0",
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

    return FeatureBuilder().build(data)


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


@st.cache_data
def match_historical_odds(predictions):

    backtest = Backtest()

    return backtest.match_data(predictions)


def evaluate_predictions(name, y, p):

    y = np.asarray(y)

    p = np.clip(
        np.asarray(p),
        0.000001,
        0.999999
    )

    correct = np.where(
        p == 0.5,
        0.5,
        (
            (p > 0.5).astype(int) == y
        ).astype(float)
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


st.title("🎾 Tennis AI Analyst 3.0")

st.caption(
    "Machine Learning | Historical Backtesting"
)

try:

    with st.spinner("Nacitam historicka data..."):

        data = load_data()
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

    st.header("1. Treninkova data")

    c1, c2, c3 = st.columns(3)

    c1.metric("Treninkove zapasy", len(train))
    c2.metric("Testovaci zapasy", len(test))
    c3.metric("Parametry", len(features))

    with st.spinner("Trenuji modely..."):

        model = train_models(train, features)

        optimizer, optimization_results = (
            optimize_models(
                dataset, train, features
            )
        )

    y = test["target"].astype(int)

    predictions = model.predict(test)

    predictions["Elo 1.2"] = (
        test["elo_probability"].to_numpy()
    )

    predictions["Optimized Logistic 2.1"] = (
        optimizer.predict(test)
    )

    predictions["Ensemble 2.1"] = np.mean(
        [
            predictions["Logistic Regression"],
            predictions["Random Forest"],
            predictions["Gradient Boosting"]
        ],
        axis=0
    )

    results = pd.DataFrame([
        evaluate_predictions(name, y, p)
        for name, p in predictions.items()
    ]).sort_values("Brier")

    st.header("2. Porovnani AI modelu")

    st.dataframe(
        results.round(4),
        hide_index=True,
        use_container_width=True
    )

    with st.expander("Optimalizace modelu"):

        st.dataframe(
            optimization_results.round(4),
            hide_index=True,
            use_container_width=True
        )

    detail = test[
        [
            "date",
            "player_a",
            "player_b",
            "surface",
            "target"
        ]
    ].copy()

    detail["ai_probability"] = predictions[
        "Optimized Logistic 2.1"
    ]

    detail["ensemble_probability"] = predictions[
        "Ensemble 2.1"
    ]

    detail["elo_probability"] = predictions[
        "Elo 1.2"
    ]

    st.header("3. Parovani historickych kurzu")

    with st.spinner(
        "Paruji zapasy s databazi Valuebetennis..."
    ):

        matched, unmatched = (
            match_historical_odds(detail)
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Celkem zapasu",
        len(detail)
    )

    c2.metric(
        "Sparovane zapasy",
        len(matched)
    )

    c3.metric(
        "Uspesnost parovani",
        f"{len(matched) / len(detail) * 100:.2f} %"
    )

    if not unmatched.empty:

        st.subheader("Duvody nesparovani")

        st.dataframe(
            unmatched["reason"]
            .value_counts()
            .rename_axis("Duvod")
            .reset_index(name="Pocet"),
            hide_index=True
        )

        with st.expander("Nesparovane zapasy"):

            st.dataframe(
                unmatched,
                hide_index=True
            )

    if matched.empty:

        st.warning(
            "Nepodarilo se sparovat zadne zapasy."
        )

        st.stop()

    st.header("4. Porovnani AI a sazkového trhu")

    backtest = Backtest()

    valid, comparison = backtest.compare_market(
        matched,
        "ai_probability"
    )

    st.metric(
        "Zapasy s platnymi kurzy",
        len(valid)
    )

    st.dataframe(
        comparison.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        comparison.set_index("Model")[
            "Uspesnost (%)"
        ]
    )

    st.subheader("Porovnani Brier Score")

    st.bar_chart(
        comparison.set_index("Model")[
            "Brier"
        ]
    )

    st.header("5. Detail historickych zapasu")

    display = valid.copy()

    display["AI A (%)"] = (
        display["ai_probability"] * 100
    )

    display["Trh otevreni A (%)"] = (
        display["market_open"] * 100
    )

    display["Trh uzavreni A (%)"] = (
        display["market_close"] * 100
    )

    display["Skutecny vitez"] = np.where(
        display["target"] == 1,
        display["player_a"],
        display["player_b"]
    )

    columns = [
        "match_date",
        "tournament",
        "player_a",
        "player_b",
        "surface",
        "AI A (%)",
        "Trh otevreni A (%)",
        "Trh uzavreni A (%)",
        "opening_a",
        "opening_b",
        "closing_a",
        "closing_b",
        "Skutecny vitez"
    ]

    st.dataframe(
        display[columns].round(3),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Stahnout sparovane zapasy",
        valid.to_csv(index=False).encode("utf-8"),
        "tennis_backtest_2025.csv",
        "text/csv"
    )

    st.info(
        "Rok 2025 je vyvojove obdobi. "
        "Vysledky nejsou nezavislym testem. "
        "Zatim nehodnotime financni ziskovost."
    )

    st.caption(
        "Zdroje: Tennis Sackmann Archive "
        "a Valuebetennis."
    )

except Exception as e:

    st.error(f"Chyba: {e}")
    st.exception(e)
