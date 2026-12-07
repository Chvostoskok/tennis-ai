from collections import defaultdict, deque
import math


class StatsModel:

    def __init__(self):
        self.history = defaultdict(
            lambda: deque(maxlen=50)
        )

        self.surface_history = defaultdict(
            lambda: deque(maxlen=50)
        )

    def number(self, match, key):
        try:
            value = float(match.get(key))

            if not math.isfinite(value):
                return None

            return value

        except (TypeError, ValueError):
            return None

    def ratio(self, a, b):
        if a is None or b is None or b <= 0:
            return None

        if a < 0 or a > b:
            return None

        return a / b

    def add(self, a, b):
        if a is None or b is None:
            return None

        return a + b

    def subtract(self, a, b):
        if a is None or b is None:
            return None

        return a - b

    def extract(self, match, own, opponent):

        svpt = self.number(match, own + "_svpt")
        ace = self.number(match, own + "_ace")
        df = self.number(match, own + "_df")

        first_in = self.number(
            match, own + "_1stIn"
        )

        first_won = self.number(
            match, own + "_1stWon"
        )

        second_won = self.number(
            match, own + "_2ndWon"
        )

        bp_saved = self.number(
            match, own + "_bpSaved"
        )

        bp_faced = self.number(
            match, own + "_bpFaced"
        )

        opp_svpt = self.number(
            match, opponent + "_svpt"
        )

        opp_first_won = self.number(
            match, opponent + "_1stWon"
        )

        opp_second_won = self.number(
            match, opponent + "_2ndWon"
        )

        opp_bp_saved = self.number(
            match, opponent + "_bpSaved"
        )

        opp_bp_faced = self.number(
            match, opponent + "_bpFaced"
        )

        serve_won = self.add(
            first_won, second_won
        )

        opp_serve_won = self.add(
            opp_first_won, opp_second_won
        )

        return {
            "ace_rate": self.ratio(ace, svpt),

            "double_fault_rate": self.ratio(
                df, svpt
            ),

            "first_serve_in": self.ratio(
                first_in, svpt
            ),

            "first_serve_won": self.ratio(
                first_won, first_in
            ),

            "second_serve_won": self.ratio(
                second_won,
                self.subtract(svpt, first_in)
            ),

            "serve_points_won": self.ratio(
                serve_won, svpt
            ),

            "return_points_won": self.ratio(
                self.subtract(
                    opp_svpt, opp_serve_won
                ),
                opp_svpt
            ),

            "break_points_saved": self.ratio(
                bp_saved, bp_faced
            ),

            "break_points_converted": self.ratio(
                self.subtract(
                    opp_bp_faced, opp_bp_saved
                ),
                opp_bp_faced
            )
        }

    def update(self, match):

        winner = match["winner_name"]
        loser = match["loser_name"]
        surface = match["surface"]

        winner_stats = self.extract(
            match, "w", "l"
        )

        loser_stats = self.extract(
            match, "l", "w"
        )

        self.history[winner].append(winner_stats)
        self.history[loser].append(loser_stats)

        self.surface_history[
            (winner, surface)
        ].append(winner_stats)

        self.surface_history[
            (loser, surface)
        ].append(loser_stats)

    def average(self, records, key, n=20):

        records = list(records)[-n:]

        values = [
            record[key]
            for record in records
            if record.get(key) is not None
        ]

        if not values:
            return None

        return sum(values) / len(values)

    def profile(self, player, surface, n=20):

        records = self.history[player]

        surface_records = self.surface_history[
            (player, surface)
        ]

        keys = [
            "ace_rate",
            "double_fault_rate",
            "first_serve_in",
            "first_serve_won",
            "second_serve_won",
            "serve_points_won",
            "return_points_won",
            "break_points_saved",
            "break_points_converted"
        ]

        result = {}

        for key in keys:

            result[key] = self.average(
                records, key, n
            )

            result["surface_" + key] = (
                self.average(
                    surface_records, key, n
                )
            )

        return result
