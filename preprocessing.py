from __future__ import annotations

import pandas as pd


def load_dataset(path: str | None = None) -> pd.DataFrame:
    from config import DATASET_PATH

    source = path or str(DATASET_PATH)
    return pd.read_csv(source)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    numeric_cols = processed.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        processed[col] = processed[col].fillna(processed[col].median())
    for col in processed.select_dtypes(exclude=["number"]).columns:
        mode = processed[col].mode(dropna=True)
        if not mode.empty:
            processed[col] = processed[col].fillna(mode.iloc[0])
    return processed


def iqr_outlier_filter(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    filtered = df.copy()
    mask = pd.Series([True] * len(filtered), index=filtered.index)
    for col in columns:
        q1 = filtered[col].quantile(0.25)
        q3 = filtered[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask &= filtered[col].between(lower, upper)
    return filtered[mask].reset_index(drop=True)


def composite_fitness_score(df: pd.DataFrame) -> pd.DataFrame:
    processed = df.copy()
    processed["composite_fitness_score"] = (
        0.35 * processed["attendance_rate"]
        + 0.25 * processed["assignment_score"]
        + 0.20 * processed["quiz_score"]
        + 0.20 * processed["practical_score"]
    )
    return processed


def one_hot_encode(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=categorical_cols, drop_first=False)


def preprocess_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = [
        "attendance_rate",
        "assignment_score",
        "quiz_score",
        "practical_score",
    ]
    processed = handle_missing_values(df)
    processed = iqr_outlier_filter(processed, required_cols)
    processed = composite_fitness_score(processed)
    processed["at_risk"] = (processed["composite_fitness_score"] < 65).astype(int)
    processed = one_hot_encode(processed, ["sport", "student_level"]) 
    return processed
