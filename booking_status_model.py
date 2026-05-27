from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


CSV_PATH = Path(__file__).resolve().parent / "booking.csv"
TARGET_COLUMN = "booking status"
ID_COLUMN = "Booking_ID"
POSITIVE_LABEL = "Canceled"
RANDOM_STATE = 42


def load_and_preprocess(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)

    # 1. Remove rows with missing values and exact duplicate rows.
    df = df.dropna()
    df = df.drop_duplicates()

    # 2. Convert date strings into model-friendly numeric features.
    if "date of reservation" in df.columns:
        parsed_date = pd.to_datetime(
            df["date of reservation"], format="%m/%d/%Y", errors="coerce"
        )
        if parsed_date.isna().mean() > 0.5:
            parsed_date = pd.to_datetime(
                df["date of reservation"], dayfirst=True, errors="coerce"
            )

        df["reservation_year"] = parsed_date.dt.year
        df["reservation_month"] = parsed_date.dt.month
        df["reservation_day"] = parsed_date.dt.day
        df["reservation_dayofweek"] = parsed_date.dt.dayofweek
        df = df.drop(columns=["date of reservation"])
        df = df.dropna()

    # 3. Separate label and feature data. Booking_ID is not used for training.
    y = df[TARGET_COLUMN]
    X = df.drop(columns=[TARGET_COLUMN, ID_COLUMN])

    return X, y


def build_model(X: pd.DataFrame) -> Pipeline:
    categorical_columns = X.select_dtypes(include=["object", "category"]).columns
    numeric_columns = X.select_dtypes(exclude=["object", "category"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
            ("num", "passthrough", numeric_columns),
        ]
    )

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )


def main() -> None:
    X, y = load_and_preprocess(CSV_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_model(X_train)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0
    )
    recall = recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)

    classes = list(pipeline.named_steps["model"].classes_)
    positive_class_index = classes.index(POSITIVE_LABEL)
    y_proba = pipeline.predict_proba(X_test)[:, positive_class_index]
    y_test_binary = (y_test == POSITIVE_LABEL).astype(int)
    auc = roc_auc_score(y_test_binary, y_proba)

    labels = [POSITIVE_LABEL, "Not_Canceled"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{label}" for label in labels],
        columns=[f"Predicted_{label}" for label in labels],
    )

    print(f"Rows used for modeling: {len(X):,}")
    print(f"Train rows: {len(X_train):,}")
    print(f"Test rows: {len(X_test):,}")
    print()
    print("Evaluation metrics")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"AUC      : {auc:.4f}")
    print()
    print("Confusion Matrix")
    print(cm_df)


if __name__ == "__main__":
    main()
