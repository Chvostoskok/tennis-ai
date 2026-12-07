import streamlit as st
import pandas as pd
import math

st.set_page_config(
    page_title="Tennis AI Analyst",
    page_icon="🎾",
    layout="wide"
)

INITIAL_ELO = 1500
K_FACTOR = 32


def expected_score(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


def prepare_data(filename):
    df = pd.read_csv(filename)

    required = [
        "tourney_date",
        "winner_name",
        "loser_name"
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"V CSV chybí sloupec: {col}")

    df["date"] = pd.to_datetime(
        df["tourney_date"].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "winner_name", "loser_name"]
    )

    return df.sort_values("date").reset_index(drop=True)


def update_ratings(matches, ratings):
    # Všechny výsledky daného dne používají
    # stejné počáteční hodnocení hráčů.
    old_ratings = ratings.copy()
    changes = {}

    for _, match in matches.iterrows():
        winner = match["winner_name"]
        loser = match["loser_name"]

        winner_rating = old_ratings.get(
            winner, INITIAL_ELO
        )
        loser_rating = old_ratings.get(
            loser, INITIAL_ELO
        )

        expected = expected_score(
            winner_rating, loser_rating
        )

        change = K_FACTOR * (1 - expected)

        changes[winner] = changes.get(winner, 0) + change
        changes[loser] = changes.get(loser, 0) - change

    for player, change in changes.items():
        ratings[player] = (
            old_ratings.get(player, INITIAL_ELO) + change
        )


def train_elo(df):
    ratings = {}

    for _, day_matches in df.groupby("date", sort=True):
        update_ratings(day_matches, ratings)

    return ratings


def backtest_2025(df, initial_ratings):
    ratings = initial_ratings.copy()
    predictions = []

    for date, day_matches in df.groupby("date", sort=True):

        # Nejdříve predikujeme všechny zápasy dne.
        for _, match in day_matches.iterrows():
            winner = match["winner_name"]
            loser = match["loser_name"]

            winner_elo = ratings.get(winner, INITIAL_ELO)
            loser_elo = ratings.get(loser, INITIAL_ELO)

            probability = expected_score(
                winner_elo, loser_elo
            )

            predictions.append({
                "Datum": date,
                "Hráč A": winner,
                "Hráč B": loser,
                "Elo A": round(winner_elo),
                "Elo B": round(loser_elo),
                "Pravděpodobnost A (%)": round(
                    probability * 100, 2
                ),
                "Skutečný vítěz": winner,
                "Správná predikce": probability >= 0.5,
                "Brier": (probability - 1) ** 2
            })

        # Až poté aktualizujeme Elo výsledky daného dne.
        update_ratings(day_matches, ratings)

    return pd.DataFrame(predictions), ratings


st.title("🎾 Tennis AI Analyst")
st.caption("Elo model – historický test ATP 2025")

try:
    train_data = prepare_data("atp_matches_2024.csv")
    test_data = prepare_data("atp_matches_2025.csv")

    st.success("Oba historické datasety byly načteny.")

    st.subheader("1. Trénování modelu")

    ratings = train_elo(train_data)

    col1, col2, col3 = st.columns(3)

    col1.metric("Zápasy 2024", len(train_data))
    col2.metric("Hráči po tréninku", len(ratings))
    col3.metric("Zápasy 2025", len(test_data))

    st.subheader("2. Testování na roce 2025")

    results, final_ratings = backtest_2025(
        test_data, ratings
    )

    total = len(results)

    if total == 0:
        st.warning("V testovacím datasetu nejsou zápasy.")
    else:
        accuracy = results["Správná predikce"].mean()
        brier = results["Brier"].mean()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Správně předpovězeno",
            f"{accuracy * 100:.2f} %"
        )

        col2.metric(
            "Počet testovaných zápasů",
            total
        )

        col3.metric(
            "Brier Score",
            f"{brier:.4f}"
        )

        st.subheader("3. Výsledky modelu")

        st.write(
            "Úspěšnost jednoduchého náhodného odhadu "
            "je přibližně 50 %. Brier Score 0.25 "
            "odpovídá odhadu 50 % u každého zápasu."
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Stáhnout výsledky backtestu",
            results.to_csv(index=False).encode("utf-8"),
            "tennis_backtest_2025.csv",
            "text/csv"
        )

        st.subheader("4. Nejlepší hráči po roce 2025")

        ranking = pd.DataFrame(
            list(final_ratings.items()),
            columns=["Hráč", "Elo"]
        ).sort_values("Elo", ascending=False)

        st.dataframe(
            ranking.head(20),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Tento test vyhodnocuje predikce vítězů, "
            "nikoliv ziskovost sázek. K výpočtu ROI "
            "potřebujeme historické kurzy před zápasy."
        )

except Exception as e:
    st.error(f"Chyba při zpracování dat: {e}")
