import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


# -----------------------------
# CONFIGURATION
# -----------------------------

RANDOM_SEED = 42
NUMBER_OF_SESSIONS = 120

OUTPUT_FOLDER = "data"
OUTPUT_FILE = os.path.join(OUTPUT_FOLDER, "workout_history.csv")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# -----------------------------
# EXERCISE PROFILES
# -----------------------------

exercise_profiles = {
    "Bench Press": {
        "starting_weight": 50,
        "starting_reps": 10,
        "progress_rate": 0.10,
    },
    "Squat": {
        "starting_weight": 70,
        "starting_reps": 10,
        "progress_rate": 0.15,
    },
    "Lat Pulldown": {
        "starting_weight": 45,
        "starting_reps": 12,
        "progress_rate": 0.08,
    },
    "Shoulder Press": {
        "starting_weight": 25,
        "starting_reps": 10,
        "progress_rate": 0.06,
    },
    "Barbell Row": {
        "starting_weight": 45,
        "starting_reps": 10,
        "progress_rate": 0.09,
    },
}


# -----------------------------
# GENERATE WORKOUT DATA
# -----------------------------

def generate_workout_data():

    workout_records = []

    start_date = datetime.now() - timedelta(days=180)

    exercise_progress = {}

    for exercise, profile in exercise_profiles.items():

        exercise_progress[exercise] = {
            "weight": profile["starting_weight"],
            "reps": profile["starting_reps"],
        }

    for session_id in range(1, NUMBER_OF_SESSIONS + 1):

        workout_date = start_date + timedelta(days=session_id * 1.5)

        exercise = random.choice(list(exercise_profiles.keys()))

        profile = exercise_profiles[exercise]
        progress = exercise_progress[exercise]

        # -----------------------------
        # RECOVERY FACTORS
        # -----------------------------

        sleep_hours = round(
            np.clip(np.random.normal(7, 1), 4, 10),
            1,
        )

        soreness = round(
            np.clip(np.random.normal(4, 2), 1, 10),
            1,
        )

        stress = round(
            np.clip(np.random.normal(4, 2), 1, 10),
            1,
        )

        # -----------------------------
        # FATIGUE CALCULATION
        # -----------------------------

        fatigue_score = (
            (10 - sleep_hours) * 0.30
            + soreness * 0.35
            + stress * 0.25
        )

        fatigue_score = round(
            np.clip(fatigue_score, 1, 10),
            2,
        )

        # -----------------------------
        # SIMULATE PROGRESS
        # -----------------------------

        if random.random() < profile["progress_rate"]:

            progress["weight"] += 2.5

        # -----------------------------
        # SIMULATE PLATEAUS
        # -----------------------------

        plateau_chance = random.random()

        if plateau_chance < 0.15:

            performance_change = 0

        else:

            performance_change = random.choice(
                [-1, 0, 0, 1]
            )

        # -----------------------------
        # FATIGUE EFFECT
        # -----------------------------

        fatigue_penalty = int(fatigue_score / 4)

        actual_reps = (
            progress["reps"]
            + performance_change
            - fatigue_penalty
        )

        actual_reps = max(4, actual_reps)

        # -----------------------------
        # WORKOUT DETAILS
        # -----------------------------

        sets = random.choice([3, 3, 3, 4])

        rpe = round(
            np.clip(
                6 + fatigue_score * 0.35
                + random.uniform(-1, 1),
                5,
                10,
            ),
            1,
        )

        training_volume = round(
            progress["weight"]
            * actual_reps
            * sets,
            2,
        )

        # -----------------------------
        # SAVE RECORD
        # -----------------------------

        workout_records.append(
            {
                "session_id": session_id,
                "date": workout_date.strftime("%Y-%m-%d"),
                "exercise": exercise,
                "weight_kg": progress["weight"],
                "sets": sets,
                "reps": actual_reps,
                "rpe": rpe,
                "sleep_hours": sleep_hours,
                "soreness": soreness,
                "stress": stress,
                "fatigue_score": fatigue_score,
                "training_volume": training_volume,
            }
        )

    return pd.DataFrame(workout_records)


# -----------------------------
# SAVE DATASET
# -----------------------------

def save_dataset():

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    workout_data = generate_workout_data()

    workout_data.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDataset generated successfully!")
    print(f"Total workout sessions: {len(workout_data)}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 5 workout records:\n")
    print(workout_data.head())

    print("\nSessions per exercise:\n")
    print(workout_data["exercise"].value_counts())


# -----------------------------
# RUN PROGRAM
# -----------------------------

if __name__ == "__main__":

    save_dataset()