import streamlit as st
import pandas as pd
import math

st.set_page_config(
    page_title="Tennis AI Analyst 1.1",
    page_icon="🎾",
    layout="wide"
)

INITIAL_ELO = 1500
K_FACTOR = 32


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
        walkovers = data["score"].astype(str).str.contains(
            r"W/O|WALKOVER",
            case=False,
            regex=True
        )
        data = data[~walkovers]

    # Konzervativni odhad dostupnosti vysledku.
    # Dataset obsahuje zacatek turnaje,
    # nikoliv presny den zapasu.
    data["available"] = (
        data["date"] + pd.Timedelta(days=21)
    )

    return data.sort_values("date")


def probability(a, b):
    return 1 / (
        1 + 10 ** ((b - a) / 400)
    )


def update(match, ratings):
    winner = match["winner_name"]
    loser = match["loser_name"]

    a = ratings.get(winner, INITIAL_ELO)
    b = ratings.get(loser, INITIAL_ELO)

    p = probability(a, b)
    change = K_FACTOR * (1 - p)

    ratings[winner] = a + change
    ratings[loser] = b - change


def run_model(data):
    ratings = {}
    pending = []
    results = []

    for date, matches in data.groupby(
        "date", sort=True
    ):

        # Pouzijeme pouze drive dostupne vysledky.
        remaining = []

        for match in pending:
            if match["available"] < date:
                update(match, ratings)
            else:
                remaining.append(match)

        pending = remaining

        for _, match in matches.iterrows():
            winner = match["winner_name"]
            loser = match["loser_name"]

            a = ratings.get(winner, INITIAL_ELO)
            b = ratings.get(loser, INITIAL_ELO)

            p = probability(a, b)

            if match["year"] == 2025:
                correct = (
                    1 if p > 0.5
                    else 0 if p < 0.5
                    else 0.5
                )

                wr = pd.to_numeric(
                    match.get("winner_rank"),
                    errors="coerce"
                )
                lr = pd.to_numeric(
                    match.get("loser_rank"),
                    errors="coerce"
                )

                rank_correct = None

                if pd.notna(wr) and pd.notna(lr):
                    rank_correct = (
                        1 if wr < lr
                        else 0 if wr > lr
                        else 0.5
                    )

                results.append({
                    "Turnaj od": date,
                    "Vítěz": winner,
                    "Poražený": loser,
                    "Elo vítěze": round(a),
                    "Elo poraženého": round(b),
                    "P vítěze (%)": round(p * 100, 2),
                    "Elo správně": correct,
                    "ATP správně": rank_correct,
                    "Brier": (1 - p) ** 2,
                    "Log Loss": -math.log(
                        max(p, 0.000001)
                    )
                })

            pending.append(match.to_dict())

    for match in pending:
        update(match, ratings)

    return pd.DataFrame(results), ratings


st.title("🎾 Tennis AI Analyst 1.1")
st.caption(
    "Trénink 2019–2024 | Historický test 2025"
)

try:
    data = load_data()

    train = data[data["year"] < 2025]
    test = data[data["year"] == 2025]

    st.success("Historická data byla načtena.")

    st.subheader("1. Historická data")

    c1, c2, c3 = st.columns(3)

    c1.metric("Tréninkové zápasy", len(train))
    c2.metric("Testovací zápasy", len(test))
    c3.metric("Tréninkové sezony", 6)

    results, ratings = run_model(data)

    if results.empty:
        st.warning("Žádné testovací zápasy.")
        st.stop()

    accuracy = results["Elo správně"].mean()
    brier = results["Brier"].mean()
    logloss = results["Log Loss"].mean()

    st.subheader("2. Výsledky Elo modelu")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Úspěšnost Elo",
        f"{accuracy * 100:.2f} %"
    )
    c2.metric("Brier Score", f"{brier:.4f}")
    c3.metric("Log Loss", f"{logloss:.4f}")

    st.subheader("3. Porovnání s žebříčkem ATP")

    comparable = results.dropna(
        subset=["ATP správně"]
    )

    if not comparable.empty:
        elo_acc = comparable["Elo správně"].mean()
        atp_acc = comparable["ATP správně"].mean()

        comparison = pd.DataFrame({
            "Model": [
                "Náhodný výběr",
                "Žebříček ATP",
                "Náš Elo model"
            ],
            "Úspěšnost (%)": [
                50,
                atp_acc * 100,
                elo_acc * 100
            ]
        })

        st.bar_chart(
            comparison.set_index("Model")
        )

        st.metric(
            "Rozdíl Elo proti ATP",
            f"{(elo_acc - atp_acc) * 100:+.2f} p. b."
        )

        st.caption(
            f"Porovnáno {len(comparable)} zápasů."
        )

    st.subheader("4. Detail výsledků")

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Stáhnout výsledky",
        results.to_csv(index=False).encode("utf-8"),
        "backtest_2025_v11.csv",
        "text/csv"
    )

    st.subheader("5. Elo žebříček")

    ranking = pd.DataFrame(
        list(ratings.items()),
        columns=["Hráč", "Elo"]
    ).sort_values("Elo", ascending=False)

    st.dataframe(
        ranking.head(30),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Zatím testujeme přesnost predikcí, "
        "nikoliv ziskovost sázek."
    )

except Exception as e:
    st.error(f"Chyba: {e}")
