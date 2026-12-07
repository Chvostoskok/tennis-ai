import pandas as pd
import numpy as np
import math

from stats_model import StatsModel
from form_model import FormModel


INITIAL_ELO = 1500
K_FACTOR = 32


class FeatureBuilder:

    def __init__(self):

        self.overall = {}
        self.surfaces = {}

        self.stats = StatsModel()
        self.form = FormModel()

        self.rng = np.random.default_rng(42)

    def probability(self, a, b):

        return 1 / (
            1 + 10 ** ((b - a) / 400)
        )

    def number(self, value):

        try:
            value = float(value)

            if math.isfinite(value):
                return value

        except (TypeError, ValueError):
            pass

        return np.nan

    def update_pair(self, ratings, winner, loser):

        a = ratings.get(winner, INITIAL_ELO)
        b = ratings.get(loser, INITIAL_ELO)

        p = self.probability(a, b)
        change = K_FACTOR * (1 - p)

        ratings[winner] = a + change
        ratings[loser] = b - change

    def player_profile(
        self, player, surface, date, match, side
    ):

        overall = self.overall.get(
            player, INITIAL_ELO
        )

        surface_elo = self.surfaces.get(
            surface, {}
        ).get(player, INITIAL_ELO)

        rank = self.number(
            match.get(side + "_rank")
        )

        if rank > 0:
            log_rank = math.log(rank)
        else:
            log_rank = np.nan

        profile = {

            "elo": overall,

            "surface_elo": surface_elo,

            "combined_elo":
                0.6 * overall + 0.4 * surface_elo,

            "log_rank": log_rank,

            "rank_points": self.number(
                match.get(side + "_rank_points")
            ),

            "age": self.number(
                match.get(side + "_age")
            ),

            "height": self.number(
                match.get(side + "_ht")
            ),

            "form5": self.form.recent_form(
                player, 5
            ),

            "form10": self.form.recent_form(
                player, 10
            ),

            "form20": self.form.recent_form(
                player, 20
            ),

            "surface_form": self.form.surface_form(
                player, surface
            ),

            "inactivity":
                self.form.inactivity(player, date),

            "history_count":
                len(self.stats.history[player])
        }

        profile.update(
            self.stats.profile(
                player, surface, n=20
            )
        )

        return profile

    def create_features(self, match):

        winner = match["winner_name"]
        loser = match["loser_name"]
        surface = match["surface"]
        date = match["date"]

        winner_profile = self.player_profile(
            winner, surface, date, match, "winner"
        )

        loser_profile = self.player_profile(
            loser, surface, date, match, "loser"
        )

        expected = self.probability(
            winner_profile["combined_elo"],
            loser_profile["combined_elo"]
        )

        # Nahodne urcime poradi hracu.
        if self.rng.random() < 0.5:

            a = winner_profile
            b = loser_profile

            player_a = winner
            player_b = loser

            target = 1

        else:

            a = loser_profile
            b = winner_profile

            player_a = loser
            player_b = winner

            target = 0

        row = {
            "date": date,
            "year": match["year"],
            "player_a": player_a,
            "player_b": player_b,
            "surface": surface,
            "target": target
        }

        for key in a:

            value_a = self.number(a[key])
            value_b = self.number(b[key])

            row["diff_" + key] = (
                value_a - value_b
            )

        row["surface_clay"] = int(
            surface == "Clay"
        )

        row["surface_grass"] = int(
            surface == "Grass"
        )

        row["surface_hard"] = int(
            surface == "Hard"
        )

        row["best_of"] = self.number(
            match.get("best_of")
        )

        row["elo_probability"] = self.probability(
            a["combined_elo"],
            b["combined_elo"]
        )

        return row, expected

    def update(self, match):

        winner = match["winner_name"]
        loser = match["loser_name"]
        surface = match["surface"]

        self.form.update(
            winner,
            loser,
            surface,
            match["expected"],
            match["date"]
        )

        self.stats.update(match)

        self.update_pair(
            self.overall, winner, loser
        )

        if surface not in self.surfaces:
            self.surfaces[surface] = {}

        self.update_pair(
            self.surfaces[surface],
            winner,
            loser
        )

    def build(self, data):

        pending = []
        rows = []

        data = data.sort_values(
            "date", kind="stable"
        )

        for date, matches in data.groupby(
            "date", sort=True
        ):

            remaining = []

            for match in pending:

                if match["available"] < date:
                    self.update(match)

                else:
                    remaining.append(match)

            pending = remaining

            for _, match in matches.iterrows():

                row, expected = (
                    self.create_features(match)
                )

                if match["year"] >= 2020:
                    rows.append(row)

                record = match.to_dict()
                record["expected"] = expected

                pending.append(record)

        return pd.DataFrame(rows)
