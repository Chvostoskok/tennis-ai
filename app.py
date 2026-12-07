import streamlit as st
import pandas as pd
import math

from form_model import FormModel

st.set_page_config(
    page_title="Tennis AI Analyst 1.3",
    page_icon="🎾",
    layout="wide"
)

INITIAL_ELO = 1500
K_FACTOR = 32
SURFACE_WEIGHT = 0.4
FORM_WEIGHTS = [0, 50, 100, 150, 200]


@st.cache_data
def load_data():
    frames = []

    for year in range(2019, 2026):
        df = pd.read_csv(f"atp_matches_{year}.csv")
        df["year"] = year
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    data["date"] = pd.to_datetime(
        data["tourney_date"].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

    data = data.dropna(
        subset=["date", "winner_name", "loser_name"]
    )

    if "score" in data.columns:
        data = data[
            ~data["score"].astype(str).str.contains(
                r"W/O|WALKOVER",
                case=False,
                regex=True
            )
        ]

    data["surface"] = data["surface"].fillna("Unknown")

    data["available"] = (
        data["date"] + pd.Timedelta(days=21)
    )

    return data.sort_values("date", kind="stable")


def probability(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


def correctness(p):
    if p > 0.5:
        return 1
    if p < 0.5:
        return 0
    return 0.5


def combined_rating(player, surface, overall, surfaces):
    general = overall.get(player, INITIAL_ELO)

    specific = surfaces.get(surface, {}).get(
        player, INITIAL_ELO
    )

    return (
        general * (1 - SURFACE_WEIGHT)
        + specific * SURFACE_WEIGHT
    )


def update_pair(ratings, winner, loser):
    a = ratings.get(winner, INITIAL_ELO)
    b = ratings.get(loser, INITIAL_ELO)

    p = probability(a, b)
    change = K_FACTOR * (1 - p)

    ratings[winner] = a + change
    ratings[loser] = b - change


def update(match, overall, surfaces, form):
    winner = match["winner_name"]
    loser = match["loser_name"]
    surface = match["surface"]

    form.update(
        winner,
        loser,
        surface,
        match["expected"],
        match["date"]
    )

    update_pair(overall, winner, loser)

    if surface not in surfaces:
        surfaces[surface] = {}

    update_pair(surfaces[surface], winner, loser)


@st.cache_data
def run_model(data):
    overall = {}
    surfaces = {}
    form = FormModel()

    pending = []
    results = []

    for date, matches in data.groupby("date", sort=True):

        remaining = []

        for match in pending:
            if match["available"] < date:
                update(match, overall, surfaces, form)
            else:
                remaining.append(match)

        pending = remaining

        for _, match in matches.iterrows():
            winner = match["winner_name"]
            loser = match["loser_name"]
            surface = match["surface"]

            a = combined_rating(
                winner, surface, overall, surfaces
            )

            b = combined_rating(
                loser, surface, overall, surfaces
            )

            base_probability = probability(a, b)

            form_a = form.adjustment(
                winner, surface, date
            )

            form_b = form.adjustment(
                loser, surface, date
            )

            if match["year"] == 2025:

                wr = pd.to_numeric(
                    match.get("winner_rank"),
                    errors="coerce"
                )

                lr = pd.to_numeric(
                    match.get("loser_rank"),
                    errors="coerce"
                )

                atp_correct = None

                if pd.notna(wr) and pd.notna(lr):
                    atp_correct = (
                        1 if wr < lr
                        else 0 if wr > lr
                        else 0.5
                    )

                for weight in FORM_WEIGHTS:

                    adjusted_a = a + form_a * weight
                    adjusted_b = b + form_b * weight

                    p = probability(
                        adjusted_a, adjusted_b
                    )

                    results.append({
                        "Datum turnaje": date,
                        "Povrch": surface,
                        "Vítěz": winner,
                        "Poražený": loser,
                        "Váha formy": weight,
                        "Forma vítěze": form_a,
                        "Forma poraženého": form_b,
                        "Pravděpodobnost vítěze": p,
                        "Správně": correctness(p),
                        "ATP správně": atp_correct,
                        "Brier": (1 - p) ** 2,
                        "Log Loss": -math.log(
                            max(p, 0.000001)
                        )
                    })

            record = match.to_dict()
            record["expected"] = base_probability
            pending.append(record)

    for match in pending:
        update(match, overall, surfaces, form)

    ranking = []

    last_date = data["date"].max()

    for player, rating in overall.items():
        days = form.inactivity(player, last_date)

        if days <= 365:
            ranking.append({
                "Hráč": player,
                "Celkové Elo": round(rating),
                "Antuka": round(
                    surfaces.get("Clay", {}).get(
                        player, INITIAL_ELO
                    )
                ),
                "Tráva": round(
                    surfaces.get("Grass", {}).get(
                        player, INITIAL_ELO
                    )
                ),
                "Tvrdý povrch": round(
                    surfaces.get("Hard", {}).get(
                        player, INITIAL_ELO
                    )
                ),
                "Dní od posledního turnaje": days
            })

    return pd.DataFrame(results), pd.DataFrame(ranking)


st.title("🎾 Tennis AI Analyst 1.3")

st.caption(
    "Elo + povrch + aktuální forma | Test 2025"
)

try:
    data = load_data()

    results, ranking = run_model(data)

    st.success("Historický test byl dokončen.")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Tréninkové zápasy",
        len(data[data["year"] < 2025])
    )

    c2.metric(
        "Testovací zápasy",
        len(data[data["year"] == 2025])
    )

    c3.metric("Testované modely", len(FORM_WEIGHTS))

    st.subheader("1. Porovnání vlivu aktuální formy")

    summary = results.groupby("Váha formy").agg(
        Zapasy=("Správně", "size"),
        Uspesnost=("Správně", "mean"),
        Brier=("Brier", "mean"),
        Log_Loss=("Log Loss", "mean")
    ).reset_index()

    summary["Úspěšnost (%)"] = (
        summary["Uspesnost"] * 100
    )

    summary = summary.drop(columns=["Uspesnost"])
    summary = summary.sort_values("Brier")

    st.dataframe(
        summary.round(4),
        hide_index=True,
        use_container_width=True
    )

    best = summary.iloc[0]

    baseline = summary[
        summary["Váha formy"] == 0
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Nejlepší váha formy",
        int(best["Váha formy"])
    )

    c2.metric(
        "Úspěšnost modelu",
        f"{best['Úspěšnost (%)']:.2f} %",
        f"{best['Úspěšnost (%)'] - baseline['Úspěšnost (%)']:+.2f} p. b."
    )

    c3.metric(
        "Brier Score",
        f"{best['Brier']:.4f}",
        f"{best['Brier'] - baseline['Brier']:+.4f}",
        delta_color="inverse"
    )

    st.subheader("2. Porovnání s žebříčkem ATP")

    best_results = results[
        results["Váha formy"] == best["Váha formy"]
    ]

    comparable = best_results.dropna(
        subset=["ATP správně"]
    )

    if not comparable.empty:

        elo_acc = comparable["Správně"].mean()
        atp_acc = comparable["ATP správně"].mean()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Náš model",
            f"{elo_acc * 100:.2f} %"
        )

        c2.metric(
            "Žebříček ATP",
            f"{atp_acc * 100:.2f} %"
        )

        c3.metric(
            "Rozdíl proti ATP",
            f"{(elo_acc-atp_acc)*100:+.2f} p. b."
        )

    st.subheader("3. Úspěšnost podle povrchu")

    surface_summary = best_results.groupby(
        "Povrch"
    ).agg(
        Zapasy=("Správně", "size"),
        Uspesnost=("Správně", "mean"),
        Brier=("Brier", "mean")
    ).reset_index()

    surface_summary["Uspesnost"] *= 100

    st.dataframe(
        surface_summary.round(4),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("4. Žebříček nedávno aktivních hráčů")

    if not ranking.empty:
        ranking = ranking.sort_values(
            "Celkové Elo", ascending=False
        )

        st.dataframe(
            ranking.head(50),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("5. Detail predikcí")

    st.dataframe(
        best_results,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Stáhnout výsledky všech modelů",
        results.to_csv(index=False).encode("utf-8"),
        "backtest_2025_v13.csv",
        "text/csv"
    )

    st.info(
        "Rok 2025 slouží k ladění modelu. "
        "Nezávislé ověření provedeme na roce 2026. "
        "Ziskovost bez historických kurzů nehodnotíme."
    )

except Exception as e:
    st.error(f"Chyba: {e}")
