import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score
)


class MLModel:

    def __init__(self):

        self.models = {

            "Logistic Regression": Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=2000,
                    C=1.0,
                    random_state=42
                ))
            ]),

            "Random Forest": Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median",
                    add_indicator=True
                )),
                ("model", RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=2
                ))
            ]),

            "Gradient Boosting":
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=30,
                    early_stopping=False,
                    random_state=42
                )
        }

        self.features = []

    def prepare(self, data):

        return data.reindex(
            columns=self.features
        ).apply(
            pd.to_numeric,
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        )

    def train(self, data, features):

        self.features = list(features)

        X = self.prepare(data)
        y = data["target"].astype(int)

        for name, model in self.models.items():
            model.fit(X, y)

    def predict(self, data):

        X = self.prepare(data)

        predictions = {}

        for name, model in self.models.items():

            predictions[name] = (
                model.predict_proba(X)[:, 1]
            )

        return predictions

    def evaluate(self, data):

        y = data["target"].astype(int)

        predictions = self.predict(data)

        results = []

        for name, probabilities in predictions.items():

            probabilities = np.clip(
                probabilities,
                0.000001,
                0.999999
            )

            predicted = (
                probabilities >= 0.5
            ).astype(int)

            results.append({
                "Model": name,

                "Zapasy": len(y),

                "Uspesnost (%)":
                    accuracy_score(
                        y, predicted
                    ) * 100,

                "Brier":
                    brier_score_loss(
                        y, probabilities
                    ),

                "Log Loss":
                    log_loss(
                        y, probabilities,
                        labels=[0, 1]
                    ),

                "ROC AUC":
                    roc_auc_score(
                        y, probabilities
                    )
                    if y.nunique() == 2
                    else np.nan
            })

        return pd.DataFrame(
            results
        ).sort_values("Brier")
