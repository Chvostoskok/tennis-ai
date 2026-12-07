import pandas as pd
import numpy as np
import unicodedata
import re

from sklearn.metrics import (
    brier_score_loss,
    log_loss
)


class Backtest:

    def normalize_name(self, name):

        name = unicodedata.normalize(
            "NFKD", str(name)
        )

        name = "".join(
            c for c in name
            if not unicodedata.combining(c)
        )

        name = name.lower()

        return re.sub(
            r"[^a-z0-9]", "", name
        )

    def pair_key(self, a, b):

        return "|".join(sorted([
            self.normalize_name(a),
            self.normalize_name(b)
        ]))

    def load_odds(self):

        odds = pd.read_csv(
            "valuebetennis-matchs-2025.csv",
            sep=";",
            encoding="utf-8-sig",
            low_memory=False
        )

        odds = odds[
            odds["genre"] == "atp"
        ].copy()

        odds = odds[
            ~odds["categorie"].isin([
                "Challenger", "ITF"
            ])
        ].copy()

        odds["match_date"] = pd.to_datetime(
            odds["date"],
            errors="coerce"
        ).dt.normalize()

        odds["pair"] = [
            self.pair_key(a, b)
            for a, b in zip(
                odds["joueur1"],
                odds["joueur2"]
            )
        ]

        odds = odds.dropna(
            subset=["match_date"]
        )

        return odds

    def match_data(self, predictions):

        odds = self.load_odds()

        groups = {
            key: group
            for key, group in odds.groupby("pair")
        }

        surface_map = {
            "Hard": "dur",
            "Clay": "terre battue",
            "Grass": "gazon"
        }

        matched = []
        unmatched = []

        for _, row in predictions.iterrows():

            a = row["player_a"]
            b = row["player_b"]

            date = pd.Timestamp(row["date"])

            key = self.pair_key(a, b)

            candidates = groups.get(key)

            if candidates is None:

                unmatched.append({
                    "player_a": a,
                    "player_b": b,
                    "reason": "Nenalezena dvojice"
                })

                continue

            candidates = candidates[
                (
                    candidates["match_date"]
                    >= date
                )
                & (
                    candidates["match_date"]
                    <= date + pd.Timedelta(days=21)
                )
            ]

            surface = surface_map.get(
                row["surface"]
            )

            if surface is not None:

                candidates = candidates[
                    candidates["surface"] == surface
                ]

            if len(candidates) != 1:

                unmatched.append({
                    "player_a": a,
                    "player_b": b,
                    "reason": "Nejednoznacna shoda"
                })

                continue

            match = candidates.iloc[0]

            same_order = (
                self.normalize_name(a)
                == self.normalize_name(
                    match["joueur1"]
                )
            )

            if same_order:

                opening_a = match["cote1_ouverture"]
                opening_b = match["cote2_ouverture"]

                closing_a = match["cote1_cloture"]
                closing_b = match["cote2_cloture"]

                player_a_id = match["joueur1_id"]
                player_b_id = match["joueur2_id"]

            else:

                opening_a = match["cote2_ouverture"]
                opening_b = match["cote1_ouverture"]

                closing_a = match["cote2_cloture"]
                closing_b = match["cote1_cloture"]

                player_a_id = match["joueur2_id"]
                player_b_id = match["joueur1_id"]

            winner_id = match["vainqueur_id"]

            if pd.isna(winner_id) or winner_id not in [
                player_a_id, player_b_id
            ]:
                continue

            actual = int(
                winner_id == player_a_id
            )

            if actual != int(row["target"]):

                unmatched.append({
                    "player_a": a,
                    "player_b": b,
                    "reason": "Rozdilny vysledek"
                })

                continue

            record = row.to_dict()

            record.update({
                "match_id": match["match_id"],
                "match_date": match["match_date"],
                "tournament": match["tournoi"],
                "opening_a": opening_a,
                "opening_b": opening_b,
                "closing_a": closing_a,
                "closing_b": closing_b,
                "score": match["score"]
            })

            matched.append(record)

        result = pd.DataFrame(matched)

        if not result.empty:

            duplicate = result[
                "match_id"
            ].duplicated(keep=False)

            result = result[~duplicate].copy()

        return result, pd.DataFrame(unmatched)

    def market_probability(self, odds_a, odds_b):

        a = 1 / odds_a
        b = 1 / odds_b

        return a / (a + b)

    def compare_market(self, data, model_column):

        data = data.copy()

        columns = [
            "opening_a",
            "opening_b",
            "closing_a",
            "closing_b",
            model_column
        ]

        for col in columns:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        data = data.dropna(subset=columns)

        data = data[
            (data["opening_a"] > 1)
            & (data["opening_b"] > 1)
            & (data["closing_a"] > 1)
            & (data["closing_b"] > 1)
            & data[model_column].between(0, 1)
        ].copy()

        if data.empty:

            raise ValueError(
                "Chybi platne historicke kurzy."
            )

        data["market_open"] = (
            self.market_probability(
                data["opening_a"],
                data["opening_b"]
            )
        )

        data["market_close"] = (
            self.market_probability(
                data["closing_a"],
                data["closing_b"]
            )
        )

        y = data["target"].astype(int)

        models = {
            "AI": model_column,
            "Trh - otevreni": "market_open",
            "Trh - uzavreni": "market_close"
        }

        results = []

        for name, column in models.items():

            p = np.clip(
                data[column].to_numpy(),
                0.000001,
                0.999999
            )

            correct = np.where(
                p == 0.5,
                0.5,
                (
                    (p > 0.5).astype(int)
                    == y.to_numpy()
                ).astype(float)
            )

            results.append({
                "Model": name,
                "Zapasy": len(data),
                "Uspesnost (%)":
                    correct.mean() * 100,
                "Brier":
                    brier_score_loss(y, p),
                "Log Loss":
                    log_loss(y, p, labels=[0, 1])
            })

        return data, pd.DataFrame(
            results
        ).sort_values("Brier")
