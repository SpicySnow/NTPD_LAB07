import json
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


RANDOM_STATE = 122331
FEATURE_COUNT = 6
REFERENCE_SAMPLES = 700
PRODUCTION_SAMPLES = 350
REPORTS_DIR = Path("reports")
DATA_DIR = Path("data")


def create_reference_dataset():
    X, y = make_classification(
        n_samples=REFERENCE_SAMPLES,
        n_features=FEATURE_COUNT,
        n_informative=4,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        class_sep=1.4,
        flip_y=0.03,
        random_state=RANDOM_STATE,
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(FEATURE_COUNT)])
    df["target"] = y
    return df


def create_production_dataset():
    X, y = make_classification(
        n_samples=PRODUCTION_SAMPLES,
        n_features=FEATURE_COUNT,
        n_informative=4,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        class_sep=0.85,
        flip_y=0.09,
        random_state=RANDOM_STATE + 7,
    )
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(FEATURE_COUNT)])

    # Kontrolowane przesuniecie rozkladow cech symuluje dane produkcyjne.
    df["feature_0"] = df["feature_0"] + 1.2
    df["feature_2"] = df["feature_2"] * 1.6
    df["feature_4"] = df["feature_4"] - 0.8
    df["target"] = y
    return df


def add_predictions(model, df):
    features = df.drop(columns=["target"])
    result = df.copy()
    result["prediction"] = model.predict(features)
    return result


def calculate_metrics(df):
    return {
        "accuracy": round(accuracy_score(df["target"], df["prediction"]), 4),
        "precision": round(precision_score(df["target"], df["prediction"]), 4),
        "recall": round(recall_score(df["target"], df["prediction"]), 4),
    }


def detect_drift(reference_df, production_df):
    drifted_features = []
    feature_columns = [f"feature_{i}" for i in range(FEATURE_COUNT)]

    for column in feature_columns:
        reference_mean = reference_df[column].mean()
        production_mean = production_df[column].mean()
        reference_std = reference_df[column].std()
        if reference_std == 0:
            continue

        mean_shift = abs(production_mean - reference_mean) / reference_std
        if mean_shift > 0.5:
            drifted_features.append(
                {
                    "feature": column,
                    "reference_mean": round(float(reference_mean), 4),
                    "production_mean": round(float(production_mean), 4),
                    "mean_shift_in_std": round(float(mean_shift), 4),
                }
            )

    return drifted_features


def save_reports(reference_df, production_df):
    data_definition = DataDefinition(
        numerical_columns=[f"feature_{i}" for i in range(FEATURE_COUNT)],
        classification=[
            BinaryClassification(
                target="target",
                prediction_labels="prediction",
                pos_label=1,
            )
        ],
    )
    reference_dataset = Dataset.from_pandas(
        reference_df,
        data_definition=data_definition,
    )
    production_dataset = Dataset.from_pandas(
        production_df,
        data_definition=data_definition,
    )

    data_drift_report = Report(metrics=[DataDriftPreset()])
    data_drift_snapshot = data_drift_report.run(
        current_data=production_dataset,
        reference_data=reference_dataset,
    )
    data_drift_snapshot.save_html(str(REPORTS_DIR / "data_drift_report.html"))

    classification_report = Report(metrics=[ClassificationPreset()])
    classification_snapshot = classification_report.run(
        current_data=production_dataset,
        reference_data=reference_dataset,
    )
    classification_snapshot.save_html(
        str(REPORTS_DIR / "classification_quality_report.html")
    )


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    reference_df = create_reference_dataset()
    production_df = create_production_dataset()

    X_train, _, y_train, _ = train_test_split(
        reference_df.drop(columns=["target"]),
        reference_df["target"],
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=reference_df["target"],
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    reference_scored = add_predictions(model, reference_df)
    production_scored = add_predictions(model, production_df)

    reference_scored.to_csv(DATA_DIR / "reference_data.csv", index=False)
    production_scored.to_csv(DATA_DIR / "production_data.csv", index=False)

    save_reports(reference_scored, production_scored)

    reference_metrics = calculate_metrics(reference_scored)
    production_metrics = calculate_metrics(production_scored)
    drifted_features = detect_drift(reference_scored, production_scored)

    summary = {
        "random_state": RANDOM_STATE,
        "reference_shape": list(reference_scored.shape),
        "production_shape": list(production_scored.shape),
        "reference_metrics": reference_metrics,
        "production_metrics": production_metrics,
        "accuracy_drop": round(
            reference_metrics["accuracy"] - production_metrics["accuracy"],
            4,
        ),
        "drifted_features": drifted_features,
        "data_drift_report": str(REPORTS_DIR / "data_drift_report.html"),
        "classification_quality_report": str(
            REPORTS_DIR / "classification_quality_report.html"
        ),
    }

    (REPORTS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("=== Podglad danych referencyjnych ===")
    print(reference_scored.head())
    print("\n=== Podglad danych produkcyjnych ===")
    print(production_scored.head())
    print("\n=== Rozmiary danych ===")
    print(f"Reference: {reference_scored.shape}")
    print(f"Production: {production_scored.shape}")
    print("\n=== Typy kolumn ===")
    print(reference_scored.dtypes)
    print("\n=== Metryki modelu ===")
    print(f"Reference: {reference_metrics}")
    print(f"Production: {production_metrics}")
    print(f"Accuracy drop: {summary['accuracy_drop']}")
    print("\n=== Cechy z wykrytym przesunieciem sredniej ===")
    print(drifted_features)
    print("\nRaporty zapisano w katalogu reports/")


if __name__ == "__main__":
    main()
