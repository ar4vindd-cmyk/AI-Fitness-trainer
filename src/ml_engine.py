import os

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from feature_engineering import build_features


# --------------------------------
# MODEL PATH
# --------------------------------

MODEL_FOLDER = "models"

MODEL_PATH = os.path.join(
    MODEL_FOLDER,
    "performance_model.joblib",
)


# --------------------------------
# MODEL FEATURES
# --------------------------------

NUMERICAL_FEATURES = [

    "weight_kg",

    "sleep_hours",
    "soreness",
    "stress",

    "last_reps",
    "last_weight",
    "last_rpe",
    "last_fatigue",

    "avg_reps_last_3",
    "avg_weight_last_3",
    "avg_rpe_last_3",
    "avg_fatigue_last_3",

    "days_since_last_session",

    "avg_performance_last_3",
    "performance_trend",

    "volume_last_3",

    "avg_prediction_error_last_5",
]


CATEGORICAL_FEATURES = [

    "exercise",

]


TARGET = "reps"


# --------------------------------
# PREPARE ML DATA
# --------------------------------

def prepare_ml_data():

    data = build_features()

    required_columns = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET]
    )

    ml_data = data[
        required_columns
    ].copy()

    # First session of each exercise has
    # no previous workout history.
    ml_data = ml_data.dropna()

    ml_data = ml_data.reset_index(
        drop=True
    )

    return ml_data


# --------------------------------
# TIME-BASED TRAIN TEST SPLIT
# --------------------------------

def split_data(ml_data):

    split_index = int(
        len(ml_data) * 0.80
    )

    train_data = ml_data.iloc[
        :split_index
    ]

    test_data = ml_data.iloc[
        split_index:
    ]

    X_train = train_data[
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
    ]

    y_train = train_data[TARGET]

    X_test = test_data[
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
    ]

    y_test = test_data[TARGET]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


# --------------------------------
# BUILD ML PIPELINE
# --------------------------------

def build_model():

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "categorical",

                OneHotEncoder(
                    handle_unknown="ignore"
                ),

                CATEGORICAL_FEATURES,
            ),

            (
                "numerical",

                "passthrough",

                NUMERICAL_FEATURES,
            ),

        ]
    )

    model = RandomForestRegressor(

        n_estimators=300,

        max_depth=10,

        min_samples_leaf=2,

        random_state=42,

    )

    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor,
            ),

            (
                "model",
                model,
            ),

        ]
    )

    return pipeline


# --------------------------------
# TRAIN MODEL
# --------------------------------

def train_model():

    print("\nPreparing workout data...")

    ml_data = prepare_ml_data()

    print(
        f"Usable workout records: "
        f"{len(ml_data)}"
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,

    ) = split_data(ml_data)

    print(
        f"Training records: "
        f"{len(X_train)}"
    )

    print(
        f"Testing records: "
        f"{len(X_test)}"
    )

    model = build_model()

    print("\nTraining model...")

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    print("\nMODEL EVALUATION")
    print("-" * 40)

    print(
        f"Mean Absolute Error: "
        f"{mae:.2f} reps"
    )

    print(
        f"R² Score: "
        f"{r2:.3f}"
    )

    print(
        "\nPREDICTED VS ACTUAL"
    )

    comparison = pd.DataFrame({

        "Actual Reps":
            y_test.values,

        "Predicted Reps":
            predictions.round(1),

        "Error":
            abs(
                y_test.values
                - predictions
            ).round(1),

    })

    print(
        comparison
        .head(15)
        .to_string(index=False)
    )

    # Save trained model

    os.makedirs(
        MODEL_FOLDER,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
    )

    print(
        f"\nModel saved to: "
        f"{MODEL_PATH}"
    )

    return model


# --------------------------------
# LOAD SAVED MODEL
# --------------------------------

def load_model():

    if not os.path.exists(
        MODEL_PATH
    ):

        raise FileNotFoundError(

            "No trained model found. "
            "Run ml_engine.py first."

        )

    model = joblib.load(
        MODEL_PATH
    )

    return model


# --------------------------------
# RUN DIRECTLY
# --------------------------------

if __name__ == "__main__":

    train_model()