Python

import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Tennis AI Analyst",
    page_icon="🎾",
    layout="wide"
)

st.title("🎾 Tennis AI Analyst")
st.caption("Analýza tenisových zápasů a hledání hodnotných kurzů")

STAKE = 100

st.info(
    "První verze analytického systému. "
    "Zatím pracuje s pravděpodobnostmi zadanými uživatelem."
)

st.subheader("Nahraj data zápasů")

st.write(
    "Nahraj CSV soubor se sloupci: "
    "zapas, trh, kurz, pravdepodobnost"
)

uploaded_file = st.file_uploader(
    "Vyber CSV soubor",
    type=["csv"]
)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)

        required = [
            "zapas",
            "trh",
            "kurz",
            "pravdepodobnost"
        ]

        if not all(col in df.columns for col in required):
            st.error("CSV soubor nemá požadované sloupce.")
        else:
            df["kurz"] = pd.to_numeric(df["kurz"])
            df["pravdepodobnost"] = pd.to_numeric(
                df["pravdepodobnost"]
            )

            if (
                (df["kurz"] <= 1).any()
                or (df["pravdepodobnost"] < 0).any()
                or (df["pravdepodobnost"] > 100).any()
            ):
                st.error("Zkontroluj kurzy a pravděpodobnosti.")
            else:
                df["fair_kurz"] = (
                    100 / df["pravdepodobnost"]
                )

                df["EV_Kc"] = (
                    df["pravdepodobnost"] / 100
                    * df["kurz"] * STAKE
                    - STAKE
                )

                df["EV_procenta"] = (
                    df["pravdepodobnost"] / 100
                    * df["kurz"] - 1
                ) * 100

                st.subheader("Výsledky analýzy")

                minimum = st.slider(
                    "Minimální očekávaná hodnota (%)",
                    min_value=-20,
                    max_value=30,
                    value=3
                )

                candidates = df[
                    df["EV_procenta"] >= minimum
                ].sort_values(
                    "EV_procenta",
                    ascending=False
                )

                st.metric(
                    "Potenciálně zajímavé sázky",
                    len(candidates)
                )

                st.dataframe(
                    candidates,
                    use_container_width=True
                )

                st.download_button(
                    "Stáhnout výsledky CSV",
                    df.to_csv(index=False).encode("utf-8"),
                    "analyza_tenisu.csv",
                    "text/csv"
                )

    except Exception as e:
        st.error(f"Chyba při zpracování dat: {e}")

else:
    st.write("Zatím čekám na první data.")
    st.write("Fixní vklad pro výpočty: 100 Kč")
