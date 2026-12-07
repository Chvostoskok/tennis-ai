import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import brier_score_loss, log_loss


class Optimizer:

    def __init__(self):

        self.results = []
        self.best_model = None
        self.best_features = None
        self.best_score = float("inf")
        self.best_c = None

    def feature_groups(self, features):

        form = [
            f for f in features
            if "form" in f
        ]

        physical = [
            f for f in features
            if f in ["diff_age", "diff_height"]
        ]

        stats = [
            f for f in features
            if any(k in f for k in [
                "ace_rate",
                "double_fault",
                "first_serve",
                "second_serve",
                "serve_points",
                "return_points",
                "break_points"
            ])
        ]

        surface_stats = [
            f for f in stats
            if f.startswith("diff_surface_")
        ]

        redundant = [
            "diff_combined_elo",
            "elo_probability"
        ]

        return {
            "Vsechny parametry": features,

            "Bez aktualni formy": [
                f for f in features
                if f not in form
            ],

            "Bez veku a vysky": [
                f for f in features
                if f not in physical
            ],

            "Bez hernich statistik": [
                f for f in features
                if f not in stats
            ],

            "Bez statistik povrchu": [
                f for f in features
                if f not in surface_stats
            ],

            "Bez redundantniho Elo": [
                f for f in features
                if f not in redundant
            ],

            "Pouze zakladni parametry": [
                f for f in features
                if f not in form + stats + physical
            ]
        }

    def prepare(self, data, features):

        return data.reindex(
            columns=features
        ).apply(
            pd.to_numeric,
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    def mirror(self, X):

        mirrored = X.copy()

        for col in mirrored.columns:

            if col.startswith("diff_"):
                mirrored[col] = -mirrored[col]

            elif col == "elo_probability":
                mirrored[col] = 1 - mirrored[col]

        return mirrored

    def create_model(self, c):

        return Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                add_indicator=True
            )),

            ("scaler", StandardScaler()),

            ("model", LogisticRegression(
                C=c,
                max_iter=2000,
                random_state=42
            ))
        ])

    def symmetric_predict(self, model, X):

        p1 = model.predict_proba(X)[:, 1]

        p2 = model.predict_proba(
            self.mirror(X)
        )[:, 1]

        return (p1 + 1 - p2) / 2

    def fit_model(self, data, features, c):

        X = self.prepare(data, features)
        y = data["target"].astype(int)

        X_train = pd.concat(
            [X, self.mirror(X)],
            ignore_index=True
        )

        y_train = pd.concat(
            [y, 1 - y],
            ignore_index=True
        )

        model = self.create_model(c)

        model.fit(X_train, y_train)

        return model

    def optimize(self, dataset, features):

        self.results = []
        self.best_score = float("inf")

        cutoff = pd.Timestamp("2024-01-01")

        train = dataset[
            (dataset["year"] < 2024)
            & (
                dataset["date"]
                + pd.Timedelta(days=21)
                < cutoff
            )
        ].copy()

        validation = dataset[
            dataset["year"] == 2024
        ].copy()

        if train.empty or validation.empty:
            raise ValueError(
                "Chybi data pro optimalizaci."
            )

        y_val = validation["target"].astype(int)

        groups = self.feature_groups(features)

        c_values = [
            0.001,
            0.01,
            0.1,
            1.0,
            10.0
        ]

        for group_name, selected in groups.items():

            selected = [
                f for f in selected
                if train[f].notna().any()
            ]

            X_val = self.prepare(
                validation, selected
            )

            for c in c_values:

                model = self.fit_model(
                    train, selected, c
                )

                p = self.symmetric_predict(
                    model, X_val
                )

                p = np.clip(
                    p, 0.000001, 0.999999
                )

                accuracy = np.where(
                    p == 0.5,
                    0.5,
                    (
                        (p > 0.5).astype(int)
                        == y_val.to_numpy()
                    ).astype(float)
                ).mean()

                brier = brier_score_loss(
                    y_val, p
                )

                loss = log_loss(
                    y_val, p,
                    labels=[0, 1]
                )

                self.results.append({
                    "Kombinace": group_name,
                    "C": c,
                    "Parametry": len(selected),
                    "Uspesnost (%)": accuracy * 100,
                    "Brier": brier,
                    "Log Loss": loss
                })

                if brier < self.best_score:

                    self.best_score = brier
                    self.best_features = selected
                    self.best_c = c

        return pd.DataFrame(
            self.results
        ).sort_values("Brier")

    def refit(self, train):

        self.best_model = self.fit_model(
            train,
            self.best_features,
            self.best_c
        )

    def predict(self, data):

        X = self.prepare(
            data, self.best_features
        )

        return self.symmetric_predict(
            self.best_model, X
        )
