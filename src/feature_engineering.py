import pandas as pd
import numpy as np

from database import load_all_workouts


# --------------------------------
# BASIC DATA PREPARATION
# --------------------------------

def prepare_workout_data(workout_data):

    data = workout_data.copy()

    data["date"] = pd.to_datetime(
        data["date"]
    )

    data = data.sort_values(
        by=["exercise", "date", "id"]
    )

    data = data.reset_index(drop=True)

    return data


# --------------------------------
# PREVIOUS SESSION FEATURES
# --------------------------------

def add_previous_session_features(data):

    exercise_groups = data.groupby(
        "exercise"
    )

    data["last_reps"] = (
        exercise_groups["reps"]
        .shift(1)
    )

    data["last_weight"] = (
        exercise_groups["weight_kg"]
        .shift(1)
    )

    data["last_rpe"] = (
        exercise_groups["rpe"]
        .shift(1)
    )

    data["last_fatigue"] = (
        exercise_groups["fatigue_score"]
        .shift(1)
    )

    return data


# --------------------------------
# ROLLING HISTORY FEATURES
# --------------------------------

def add_rolling_features(data):

    exercise_groups = data.groupby(
        "exercise"
    )

    data["avg_reps_last_3"] = (
        exercise_groups["reps"]
        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .mean()
        )
    )

    data["avg_weight_last_3"] = (
        exercise_groups["weight_kg"]
        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .mean()
        )
    )

    data["avg_rpe_last_3"] = (
        exercise_groups["rpe"]
        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .mean()
        )
    )

    data["avg_fatigue_last_3"] = (
        exercise_groups["fatigue_score"]
        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .mean()
        )
    )

    return data


# --------------------------------
# DAYS SINCE LAST EXERCISE SESSION
# --------------------------------

def add_recovery_time_feature(data):

    data["days_since_last_session"] = (
        data.groupby("exercise")["date"]
        .diff()
        .dt.days
    )

    return data


# --------------------------------
# PERFORMANCE SCORE
# --------------------------------

def add_performance_features(data):

    data["performance_score"] = (
        data["weight_kg"]
        * data["reps"]
    )

    exercise_groups = data.groupby(
        "exercise"
    )

    data["last_performance_score"] = (
        exercise_groups[
            "performance_score"
        ]
        .shift(1)
    )

    data["avg_performance_last_3"] = (
        exercise_groups[
            "performance_score"
        ]
        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .mean()
        )
    )

    return data


# --------------------------------
# PERFORMANCE TREND
# --------------------------------

def add_performance_trend(data):

    data["performance_trend"] = (

        data["last_performance_score"]
        - data["avg_performance_last_3"]

    ) / data[
        "avg_performance_last_3"
    ].replace(0, np.nan)

    data["performance_trend"] = (
        data["performance_trend"]
        .fillna(0)
    )

    return data


# --------------------------------
# RECENT TRAINING VOLUME
# --------------------------------

def add_recent_volume(data):

    data["volume_last_3"] = (

        data.groupby("exercise")[
            "training_volume"
        ]

        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=3,
                min_periods=1,
            )
            .sum()
        )
    )

    return data


# --------------------------------
# PREDICTION ERROR HISTORY
# --------------------------------

def add_prediction_error_features(data):

    data["avg_prediction_error_last_5"] = (

        data.groupby("exercise")[
            "prediction_error"
        ]

        .transform(
            lambda values:
            values.shift(1)
            .rolling(
                window=5,
                min_periods=1,
            )
            .mean()
        )
    )

    data[
        "avg_prediction_error_last_5"
    ] = (

        data[
            "avg_prediction_error_last_5"
        ]
        .fillna(0)
    )

    return data


# --------------------------------
# BUILD COMPLETE FEATURE DATASET
# --------------------------------

def build_features():

    workout_data = load_all_workouts()

    data = prepare_workout_data(
        workout_data
    )

    data = add_previous_session_features(
        data
    )

    data = add_rolling_features(
        data
    )

    data = add_recovery_time_feature(
        data
    )

    data = add_performance_features(
        data
    )

    data = add_performance_trend(
        data
    )

    data = add_recent_volume(
        data
    )

    data = add_prediction_error_features(
        data
    )

    return data


# --------------------------------
# TEST FEATURE ENGINEERING
# --------------------------------

def show_feature_summary():

    data = build_features()

    selected_columns = [

        "date",
        "exercise",

        "weight_kg",
        "reps",

        "last_weight",
        "last_reps",

        "avg_weight_last_3",
        "avg_reps_last_3",

        "days_since_last_session",

        "performance_trend",

        "volume_last_3",
    ]

    print("\nFEATURE ENGINEERING COMPLETE")
    print("-" * 50)

    print(
        data[selected_columns]
        .tail(15)
        .to_string(index=False)
    )

    print("\nTotal rows:")

    print(len(data))

    print("\nGenerated features:")

    for column in data.columns:

        print(f"- {column}")


# --------------------------------
# RUN DIRECTLY
# --------------------------------

if __name__ == "__main__":

    show_feature_summary()