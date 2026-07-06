import os
import sqlite3

import pandas as pd


# ================================================================
# PATHS
# ================================================================

DATABASE_FOLDER = "database"

DATABASE_PATH = os.path.join(
    DATABASE_FOLDER,
    "fitness_coach.db",
)

STARTER_DATA_PATH = os.path.join(
    "data",
    "workout_history.csv",
)


# ================================================================
# DATABASE CONNECTION
# ================================================================

def get_connection():

    os.makedirs(
        DATABASE_FOLDER,
        exist_ok=True,
    )

    return sqlite3.connect(
        DATABASE_PATH
    )


# ================================================================
# CREATE WORKOUT TABLE
# ================================================================

def create_workout_table():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS workouts (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            session_id INTEGER,

            date TEXT NOT NULL,

            exercise TEXT NOT NULL,

            weight_kg REAL NOT NULL,

            sets INTEGER NOT NULL,

            reps INTEGER NOT NULL,

            rpe REAL NOT NULL,

            sleep_hours REAL NOT NULL,

            soreness REAL NOT NULL,

            stress REAL NOT NULL,

            fatigue_score REAL,

            training_volume REAL,

            predicted_reps REAL,

            predicted_weight REAL,

            prediction_error REAL,

            data_source TEXT DEFAULT 'real'

        )
        """
    )

    connection.commit()
    connection.close()


# ================================================================
# CREATE PREDICTIONS TABLE
# ================================================================

def create_predictions_table():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            created_at TEXT NOT NULL,

            exercise TEXT NOT NULL,

            planned_weight REAL NOT NULL,

            predicted_reps REAL NOT NULL,

            expected_rep_range TEXT,

            fatigue_level TEXT,

            progress_status TEXT,

            load_action TEXT,

            recommended_weight REAL,

            status TEXT DEFAULT 'PENDING',

            completed_at TEXT

        )
        """
    )

    connection.commit()
    connection.close()


# ================================================================
# CREATE APP METADATA TABLE
# ================================================================

def create_metadata_table():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS app_metadata (

            key TEXT PRIMARY KEY,

            value TEXT NOT NULL

        )
        """
    )

    cursor.execute(
        """
        INSERT OR IGNORE INTO app_metadata (
            key,
            value
        )

        VALUES (
            'last_retrained_count',
            '0'
        )
        """
    )

    connection.commit()
    connection.close()


# ================================================================
# DATABASE EMPTY CHECK
# ================================================================

def database_is_empty():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM workouts
        """
    )

    record_count = cursor.fetchone()[0]

    connection.close()

    return record_count == 0


# ================================================================
# IMPORT STARTER DATA
# ================================================================

def import_starter_data():

    if not os.path.exists(
        STARTER_DATA_PATH
    ):

        print(
            "Starter dataset not found."
        )

        return

    if not database_is_empty():

        print(
            "Database already contains "
            "workout data."
        )

        return

    workout_data = pd.read_csv(
        STARTER_DATA_PATH
    )

    workout_data[
        "predicted_reps"
    ] = None

    workout_data[
        "predicted_weight"
    ] = None

    workout_data[
        "prediction_error"
    ] = None

    workout_data[
        "data_source"
    ] = "starter"

    connection = get_connection()

    workout_data.to_sql(
        "workouts",
        connection,
        if_exists="append",
        index=False,
    )

    connection.close()

    print(
        f"{len(workout_data)} starter "
        "workouts imported."
    )


# ================================================================
# LOAD ALL WORKOUTS
# ================================================================

def load_all_workouts():

    connection = get_connection()

    workout_data = pd.read_sql_query(
        """
        SELECT *
        FROM workouts

        ORDER BY date, id
        """,
        connection,
    )

    connection.close()

    return workout_data


# ================================================================
# LOAD EXERCISE HISTORY
# ================================================================

def load_exercise_history(
    exercise,
):

    connection = get_connection()

    workout_data = pd.read_sql_query(
        """
        SELECT *
        FROM workouts

        WHERE exercise = ?

        ORDER BY date, id
        """,
        connection,

        params=(
            exercise,
        ),
    )

    connection.close()

    return workout_data


# ================================================================
# SAVE REAL WORKOUT
# ================================================================

def save_workout(
    date,
    exercise,
    weight_kg,
    sets,
    reps,
    rpe,
    sleep_hours,
    soreness,
    stress,
    fatigue_score,
    training_volume,
    predicted_reps=None,
    predicted_weight=None,
):

    connection = get_connection()
    cursor = connection.cursor()

    prediction_error = None

    if predicted_reps is not None:

        prediction_error = abs(
            reps - predicted_reps
        )

    cursor.execute(
        """
        INSERT INTO workouts (

            date,
            exercise,
            weight_kg,
            sets,
            reps,
            rpe,
            sleep_hours,
            soreness,
            stress,
            fatigue_score,
            training_volume,
            predicted_reps,
            predicted_weight,
            prediction_error,
            data_source

        )

        VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?
        )
        """,

        (
            date,
            exercise,
            weight_kg,
            sets,
            reps,
            rpe,
            sleep_hours,
            soreness,
            stress,
            fatigue_score,
            training_volume,
            predicted_reps,
            predicted_weight,
            prediction_error,
            "real",
        ),
    )

    connection.commit()
    connection.close()

    print(
        "Workout saved successfully."
    )


# ================================================================
# COUNT REAL WORKOUTS
# ================================================================

def count_real_workouts():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM workouts

        WHERE data_source = 'real'
        """
    )

    count = cursor.fetchone()[0]

    connection.close()

    return count


# ================================================================
# RETRAINING METADATA
# ================================================================

def get_last_retrained_count():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT value
        FROM app_metadata

        WHERE key = 'last_retrained_count'
        """
    )

    result = cursor.fetchone()

    connection.close()

    if result is None:
        return 0

    return int(
        result[0]
    )


def update_last_retrained_count(
    workout_count,
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO app_metadata (
            key,
            value
        )

        VALUES (
            'last_retrained_count',
            ?
        )

        ON CONFLICT(key)

        DO UPDATE SET
            value = excluded.value
        """,

        (
            str(workout_count),
        ),
    )

    connection.commit()
    connection.close()


def should_retrain_model(
    retraining_interval=5,
):

    real_count = (
        count_real_workouts()
    )

    last_retrained_count = (
        get_last_retrained_count()
    )

    new_workouts = (
        real_count
        - last_retrained_count
    )

    return {
        "should_retrain":
            new_workouts
            >= retraining_interval,

        "real_workout_count":
            real_count,

        "last_retrained_count":
            last_retrained_count,

        "new_workouts_since_retraining":
            new_workouts,
    }


# ================================================================
# DELETE TEST REAL WORKOUTS
# ================================================================

def delete_all_real_workouts():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM workouts

        WHERE data_source = 'real'
        """
    )

    deleted_count = cursor.rowcount

    connection.commit()
    connection.close()

    # Reset retraining history too

    update_last_retrained_count(
        0
    )

    print(
        f"{deleted_count} test real "
        "workouts deleted."
    )


# ================================================================
# FIND MATCHING PENDING PREDICTION
# ================================================================

def find_matching_pending_prediction(
    exercise,
    planned_weight,
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        SELECT id
        FROM predictions

        WHERE status = 'PENDING'

        AND exercise = ?

        AND ABS(
            planned_weight - ?
        ) < 0.001

        ORDER BY created_at DESC

        LIMIT 1
        """,

        (
            exercise,
            planned_weight,
        ),
    )

    result = cursor.fetchone()

    connection.close()

    if result is None:
        return None

    return result[0]


# ================================================================
# SAVE PENDING PREDICTION
# ================================================================

def save_prediction(
    report,
):

    existing_prediction_id = (
        find_matching_pending_prediction(

            exercise=report[
                "exercise"
            ],

            planned_weight=report[
                "planned_weight"
            ],
        )
    )

    if (
        existing_prediction_id
        is not None
    ):

        return {
            "prediction_id":
                existing_prediction_id,

            "created":
                False,
        }

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO predictions (

            created_at,
            exercise,
            planned_weight,
            predicted_reps,
            expected_rep_range,
            fatigue_level,
            progress_status,
            load_action,
            recommended_weight,
            status

        )

        VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, 'PENDING'
        )
        """,

        (
            pd.Timestamp.now()
            .isoformat(),

            report[
                "exercise"
            ],

            report[
                "planned_weight"
            ],

            report[
                "predicted_reps"
            ],

            report[
                "expected_rep_range"
            ],

            report[
                "fatigue_level"
            ],

            report[
                "progress_status"
            ],

            report[
                "load_action"
            ],

            report[
                "recommended_weight"
            ],
        ),
    )

    prediction_id = (
        cursor.lastrowid
    )

    connection.commit()
    connection.close()

    return {
        "prediction_id":
            prediction_id,

        "created":
            True,
    }


# ================================================================
# LOAD PENDING PREDICTIONS
# ================================================================

def load_pending_predictions():

    connection = get_connection()

    predictions = pd.read_sql_query(
        """
        SELECT *
        FROM predictions

        WHERE status = 'PENDING'

        ORDER BY created_at DESC
        """,
        connection,
    )

    connection.close()

    return predictions


# ================================================================
# COMPLETE PREDICTION
# ================================================================

def complete_prediction(
    prediction_id,
):

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute(
        """
        UPDATE predictions

        SET
            status = 'COMPLETED',

            completed_at = ?

        WHERE id = ?
        """,

        (
            pd.Timestamp.now()
            .isoformat(),

            prediction_id,
        ),
    )

    connection.commit()
    connection.close()


# ================================================================
# DATABASE SUMMARY
# ================================================================

def show_database_summary():

    workout_data = (
        load_all_workouts()
    )

    print(
        "\nDATABASE SUMMARY"
    )

    print(
        "-" * 40
    )

    print(
        f"Total workouts: "
        f"{len(workout_data)}"
    )

    print(
        "\nData sources:"
    )

    print(
        workout_data[
            "data_source"
        ]
        .value_counts()
    )

    print(
        "\nExercises:"
    )

    print(
        workout_data[
            "exercise"
        ]
        .value_counts()
    )

    print(
        "\nRetraining status:"
    )

    print(
        f"Last retrained at: "
        f"{get_last_retrained_count()} "
        f"real workouts"
    )


# ================================================================
# INITIALIZE DATABASE
# ================================================================

def initialize_database():

    create_workout_table()

    create_predictions_table()

    create_metadata_table()

    import_starter_data()

    show_database_summary()


# ================================================================
# RUN DIRECTLY
# ================================================================

if __name__ == "__main__":

    initialize_database()