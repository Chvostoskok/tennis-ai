from collections import defaultdict, deque
import math


class FormModel:

    def __init__(self):
        self.history = defaultdict(
            lambda: deque(maxlen=20)
        )

        self.surface_history = defaultdict(
            lambda: deque(maxlen=20)
        )

        self.last_match = {}

    def update(
        self, winner, loser, surface,
        expected, date
    ):
        winner_form = 1 - expected
        loser_form = -winner_form

        self.history[winner].append(winner_form)
        self.history[loser].append(loser_form)

        self.surface_history[
            (winner, surface)
        ].append(winner_form)

        self.surface_history[
            (loser, surface)
        ].append(loser_form)

        self.last_match[winner] = date
        self.last_match[loser] = date

    def recent_form(self, player, n):
        matches = list(self.history[player])[-n:]

        if not matches:
            return 0.0

        return sum(matches) / (len(matches) + 5)

    def surface_form(self, player, surface):
        matches = list(
            self.surface_history[(player, surface)]
        )[-10:]

        if not matches:
            return 0.0

        return sum(matches) / (len(matches) + 5)

    def inactivity(self, player, date):
        last = self.last_match.get(player)

        if last is None:
            return 0

        return max(0, (date - last).days)

    def adjustment(self, player, surface, date):

        form5 = self.recent_form(player, 5)
        form10 = self.recent_form(player, 10)
        form20 = self.recent_form(player, 20)

        surface = self.surface_form(
            player, surface
        )

        form = (
            0.30 * form5
            + 0.30 * form10
            + 0.20 * form20
            + 0.20 * surface
        )

        days = self.inactivity(player, date)

        decay = math.exp(
            -max(0, days - 30) / 180
        )

        return form * decay
