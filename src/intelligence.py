import pandas as pd

from database import (
    save_workout,
    count_real_workouts,
)

from feature_engineering import build_features

from ml_engine import (
    load_model,
    train_model,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


# ================================================================
# BUILD NEXT-SESSION INPUT
# ================================================================

def build_next_session_features(
    exercise,
    planned_weight,
    sleep_hours,
    soreness,
    stress,
):

    data = build_features()

    exercise_data = data[
        data["exercise"] == exercise
    ].copy()

    if exercise_data.empty:
        raise ValueError(
            f"No workout history found for {exercise}."
        )

    exercise_data = exercise_data.sort_values(
        by=["date", "id"]
    )

    last_session = exercise_data.iloc[-1]

    last_3_sessions = exercise_data.tail(3)

    # Recent history

    last_reps = last_session["reps"]
    last_weight = last_session["weight_kg"]
    last_rpe = last_session["rpe"]
    last_fatigue = last_session["fatigue_score"]

    avg_reps_last_3 = (
        last_3_sessions["reps"].mean()
    )

    avg_weight_last_3 = (
        last_3_sessions["weight_kg"].mean()
    )

    avg_rpe_last_3 = (
        last_3_sessions["rpe"].mean()
    )

    avg_fatigue_last_3 = (
        last_3_sessions[
            "fatigue_score"
        ].mean()
    )

    # Recovery time

    last_date = pd.to_datetime(
        last_session["date"]
    )

    today = pd.Timestamp.today().normalize()

    days_since_last_session = (
        today - last_date
    ).days

    days_since_last_session = max(
        0,
        days_since_last_session,
    )

    # Performance history

    performance_scores = (
        last_3_sessions["weight_kg"]
        * last_3_sessions["reps"]
    )

    avg_performance_last_3 = (
        performance_scores.mean()
    )

    last_performance_score = (
        last_session["weight_kg"]
        * last_session["reps"]
    )

    if avg_performance_last_3 > 0:

        performance_trend = (
            last_performance_score
            - avg_performance_last_3
        ) / avg_performance_last_3

    else:
        performance_trend = 0

    # Recent volume

    volume_last_3 = (
        last_3_sessions[
            "training_volume"
        ].sum()
    )

    # Prediction error history

    recent_errors = (
        exercise_data["prediction_error"]
        .dropna()
        .tail(5)
    )

    if recent_errors.empty:
        avg_prediction_error_last_5 = 0

    else:
        avg_prediction_error_last_5 = (
            recent_errors.mean()
        )

    # Current fatigue

    current_fatigue = (
        (10 - sleep_hours) * 0.30
        + soreness * 0.35
        + stress * 0.25
    )

    # Create model input

    prediction_data = pd.DataFrame(
        [
            {
                "weight_kg": planned_weight,

                "sleep_hours": sleep_hours,
                "soreness": soreness,
                "stress": stress,

                "last_reps": last_reps,
                "last_weight": last_weight,
                "last_rpe": last_rpe,
                "last_fatigue": last_fatigue,

                "avg_reps_last_3":
                    avg_reps_last_3,

                "avg_weight_last_3":
                    avg_weight_last_3,

                "avg_rpe_last_3":
                    avg_rpe_last_3,

                "avg_fatigue_last_3":
                    avg_fatigue_last_3,

                "days_since_last_session":
                    days_since_last_session,

                "avg_performance_last_3":
                    avg_performance_last_3,

                "performance_trend":
                    performance_trend,

                "volume_last_3":
                    volume_last_3,

                "avg_prediction_error_last_5":
                    avg_prediction_error_last_5,

                "exercise": exercise,
            }
        ]
    )

    return (
        prediction_data,
        current_fatigue,
    )


# ================================================================
# PREDICT NEXT SESSION
# ================================================================

def predict_next_session(
    exercise,
    planned_weight,
    sleep_hours,
    soreness,
    stress,
):

    model = load_model()

    (
        prediction_data,
        current_fatigue,

    ) = build_next_session_features(

        exercise=exercise,
        planned_weight=planned_weight,
        sleep_hours=sleep_hours,
        soreness=soreness,
        stress=stress,
    )

    feature_columns = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
    )

    prediction_data = prediction_data[
        feature_columns
    ]

    predicted_reps = model.predict(
        prediction_data
    )[0]

    predicted_reps = round(
        float(predicted_reps),
        1,
    )

    lower_range = max(
        1,
        round(predicted_reps - 1),
    )

    upper_range = round(
        predicted_reps + 1
    )

    return {
        "exercise":
            exercise,

        "planned_weight":
            planned_weight,

        "predicted_reps":
            predicted_reps,

        "expected_rep_range":
            f"{lower_range}-{upper_range}",

        "current_fatigue":
            round(current_fatigue, 2),
    }


# ================================================================
# FATIGUE CLASSIFICATION
# ================================================================

def classify_fatigue(
    fatigue_score,
):

    if fatigue_score < 3.5:
        return "LOW"

    elif fatigue_score < 5.5:
        return "MODERATE"

    else:
        return "HIGH"


# ================================================================
# PERFORMANCE TREND
# ================================================================

def classify_progress(
    exercise,
):

    data = build_features()

    exercise_data = (
        data[
            data["exercise"] == exercise
        ]
        .sort_values(
            by=["date", "id"]
        )
        .tail(5)
    )

    if len(exercise_data) < 3:
        return "INSUFFICIENT DATA"

    scores = (
        exercise_data["weight_kg"]
        * exercise_data["reps"]
    )

    first_half = (
        scores.iloc[:2].mean()
    )

    recent_half = (
        scores.iloc[-2:].mean()
    )

    if first_half == 0:
        return "STABLE"

    change = (
        recent_half - first_half
    ) / first_half

    if change > 0.03:
        return "IMPROVING"

    elif change < -0.03:
        return "DECLINING"

    else:
        return "STABLE"


# ================================================================
# LOAD RECOMMENDATION
# ================================================================

def recommend_training_load(
    fatigue_level,
    progress_status,
    planned_weight,
):

    if fatigue_level == "HIGH":

        action = "REDUCE"

        recommended_weight = (
            planned_weight * 0.95
        )

        reason = (
            "Recovery indicators suggest "
            "high fatigue."
        )

    elif progress_status == "DECLINING":

        action = "REDUCE"

        recommended_weight = (
            planned_weight * 0.95
        )

        reason = (
            "Recent performance is declining."
        )

    elif (
        fatigue_level == "LOW"
        and progress_status == "IMPROVING"
    ):

        action = "INCREASE"

        recommended_weight = (
            planned_weight * 1.025
        )

        reason = (
            "Recovery is good and recent "
            "performance is improving."
        )

    else:

        action = "MAINTAIN"

        recommended_weight = planned_weight

        reason = (
            "Current load is appropriate "
            "for the recent trend."
        )

    return {
        "action":
            action,

        "recommended_weight":
            round(
                recommended_weight,
                1,
            ),

        "reason":
            reason,
    }


# ================================================================
# COMPLETE COACHING REPORT
# ================================================================

def generate_coaching_report(
    exercise,
    planned_weight,
    sleep_hours,
    soreness,
    stress,
):

    prediction = predict_next_session(
        exercise=exercise,
        planned_weight=planned_weight,
        sleep_hours=sleep_hours,
        soreness=soreness,
        stress=stress,
    )

    fatigue_level = classify_fatigue(
        prediction["current_fatigue"]
    )

    progress_status = classify_progress(
        exercise
    )

    recommendation = recommend_training_load(
        fatigue_level=fatigue_level,
        progress_status=progress_status,
        planned_weight=planned_weight,
    )

    return {
        **prediction,

        "fatigue_level":
            fatigue_level,

        "progress_status":
            progress_status,

        "load_action":
            recommendation["action"],

        "recommended_weight":
            recommendation[
                "recommended_weight"
            ],

        "reason":
            recommendation["reason"],
    }


# ================================================================
# PLATEAU DETECTION
# ================================================================

def detect_plateau(
    exercise,
    window=6,
):

    data = build_features()

    exercise_data = (
        data[
            data["exercise"] == exercise
        ]
        .sort_values(
            by=["date", "id"]
        )
        .tail(window)
        .copy()
    )

    if len(exercise_data) < window:

        return {
            "exercise":
                exercise,

            "status":
                "INSUFFICIENT DATA",

            "sessions_analyzed":
                len(exercise_data),

            "change_percent":
                None,

            "stalled_sessions":
                0,
        }

    exercise_data["score"] = (
        exercise_data["weight_kg"]
        * exercise_data["reps"]
    )

    first_score = (
        exercise_data[
            "score"
        ].iloc[0]
    )

    latest_score = (
        exercise_data[
            "score"
        ].iloc[-1]
    )

    if first_score == 0:
        change_percent = 0

    else:

        change_percent = (
            (latest_score - first_score)
            / first_score
        ) * 100

    scores = (
        exercise_data["score"]
        .tolist()
    )

    stalled_sessions = 1

    for index in range(
        len(scores) - 1,
        0,
        -1,
    ):

        previous_score = (
            scores[index - 1]
        )

        current_score = (
            scores[index]
        )

        if previous_score == 0:
            break

        session_change = abs(
            current_score
            - previous_score
        ) / previous_score

        if session_change < 0.03:
            stalled_sessions += 1

        else:
            break

    if change_percent > 5:

        status = "PROGRESSING"

    elif change_percent < -5:

        status = "DECLINING"

    elif (
        abs(change_percent) <= 3
        and stalled_sessions >= 4
    ):

        status = "PLATEAU"

    else:

        status = "STABLE"

    return {
        "exercise":
            exercise,

        "status":
            status,

        "sessions_analyzed":
            window,

        "change_percent":
            round(
                change_percent,
                2,
            ),

        "stalled_sessions":
            stalled_sessions,
    }


# ================================================================
# ANALYZE ALL PLATEAUS
# ================================================================

def analyze_all_plateaus():

    data = build_features()

    exercises = sorted(
        data["exercise"].unique()
    )

    results = []

    for exercise in exercises:

        result = detect_plateau(
            exercise
        )

        results.append(result)

    return pd.DataFrame(
        results
    )


# ================================================================
# PLATEAU DIAGNOSIS
# ================================================================

def diagnose_plateau(
    exercise,
):

    plateau_result = detect_plateau(
        exercise
    )

    data = build_features()

    recent_data = (
        data[
            data["exercise"] == exercise
        ]
        .sort_values(
            by=["date", "id"]
        )
        .tail(6)
        .copy()
    )

    if len(recent_data) < 6:

        return {
            **plateau_result,

            "average_fatigue":
                None,

            "average_rpe":
                None,

            "average_recovery_days":
                None,

            "likely_cause":
                "Not enough workout history",

            "suggestion":
                "Continue recording sessions.",
        }

    avg_fatigue = (
        recent_data[
            "fatigue_score"
        ].mean()
    )

    avg_rpe = (
        recent_data["rpe"].mean()
    )

    recovery_values = (
        recent_data[
            "days_since_last_session"
        ]
        .dropna()
    )

    if recovery_values.empty:
        avg_recovery_days = 0

    else:
        avg_recovery_days = (
            recovery_values.mean()
        )

    weight_change = (
        recent_data[
            "weight_kg"
        ].iloc[-1]
        -
        recent_data[
            "weight_kg"
        ].iloc[0]
    )

    rep_change = (
        recent_data[
            "reps"
        ].iloc[-1]
        -
        recent_data[
            "reps"
        ].iloc[0]
    )

    status = plateau_result[
        "status"
    ]

    if status == "PROGRESSING":

        likely_cause = (
            "No plateau detected"
        )

        suggestion = (
            "Continue the current "
            "progression strategy."
        )

    elif status == "DECLINING":

        if avg_fatigue >= 5:

            likely_cause = (
                "High accumulated fatigue"
            )

            suggestion = (
                "Reduce training load by "
                "5-10% or take an easier "
                "recovery session."
            )

        elif avg_rpe >= 9:

            likely_cause = (
                "Training intensity may "
                "be too high"
            )

            suggestion = (
                "Avoid taking every working "
                "set close to failure."
            )

        else:

            likely_cause = (
                "Recent performance is declining"
            )

            suggestion = (
                "Maintain or slightly reduce "
                "load while monitoring recovery."
            )

    elif status == "PLATEAU":

        if avg_fatigue >= 5:

            likely_cause = (
                "Fatigue may be hiding progress"
            )

            suggestion = (
                "Use a lighter session or "
                "deload before attempting "
                "progression."
            )

        elif avg_rpe >= 9:

            likely_cause = (
                "Repeated near-maximal effort"
            )

            suggestion = (
                "Reduce effort slightly and "
                "build reps before increasing "
                "weight."
            )

        elif (
            weight_change == 0
            and rep_change == 0
        ):

            likely_cause = (
                "No progressive overload"
            )

            suggestion = (
                "Add one rep or increase load "
                "by the smallest available amount."
            )

        elif weight_change == 0:

            likely_cause = (
                "Load has remained unchanged"
            )

            suggestion = (
                "Try a small 2-3% load increase "
                "if recovery is good."
            )

        else:

            likely_cause = (
                "Adaptation to the current "
                "training pattern"
            )

            suggestion = (
                "Change the rep range or "
                "training stimulus for the "
                "next few sessions."
            )

    else:

        likely_cause = (
            "Performance is currently stable"
        )

        suggestion = (
            "Maintain the current plan and "
            "continue collecting data."
        )

    return {
        **plateau_result,

        "average_fatigue":
            round(
                avg_fatigue,
                2,
            ),

        "average_rpe":
            round(
                avg_rpe,
                2,
            ),

        "average_recovery_days":
            round(
                avg_recovery_days,
                1,
            ),

        "likely_cause":
            likely_cause,

        "suggestion":
            suggestion,
    }


# ================================================================
# COMPLETE EXERCISE INTELLIGENCE
# ================================================================

def generate_exercise_intelligence():

    data = build_features()

    exercises = sorted(
        data["exercise"].unique()
    )

    reports = []

    for exercise in exercises:

        report = diagnose_plateau(
            exercise
        )

        reports.append(report)

    return reports


# ================================================================
# LEGACY DIRECT WORKOUT LOGGER
# ================================================================

def log_completed_workout(
    date,
    exercise,
    planned_weight,
    actual_weight,
    sets,
    actual_reps,
    rpe,
    sleep_hours,
    soreness,
    stress,
):

    prediction = predict_next_session(
        exercise=exercise,
        planned_weight=planned_weight,
        sleep_hours=sleep_hours,
        soreness=soreness,
        stress=stress,
    )

    predicted_reps = (
        prediction["predicted_reps"]
    )

    fatigue_score = (
        (10 - sleep_hours) * 0.30
        + soreness * 0.35
        + stress * 0.25
    )

    fatigue_score = round(
        fatigue_score,
        2,
    )

    training_volume = (
        actual_weight
        * actual_reps
        * sets
    )

    save_workout(
        date=date,
        exercise=exercise,
        weight_kg=actual_weight,
        sets=sets,
        reps=actual_reps,
        rpe=rpe,
        sleep_hours=sleep_hours,
        soreness=soreness,
        stress=stress,
        fatigue_score=fatigue_score,
        training_volume=training_volume,
        predicted_reps=predicted_reps,
        predicted_weight=planned_weight,
    )

    prediction_error = abs(
        actual_reps
        - predicted_reps
    )

    real_workout_count = (
        count_real_workouts()
    )

    retrained = False

    if (
        real_workout_count > 0
        and real_workout_count % 5 == 0
    ):

        train_model()

        retrained = True

    return {
        "predicted_reps":
            predicted_reps,

        "actual_reps":
            actual_reps,

        "prediction_error":
            round(
                prediction_error,
                2,
            ),

        "real_workout_count":
            real_workout_count,

        "model_retrained":
            retrained,
    }


# ================================================================
# SAFE DIRECT TEST
# ================================================================

if __name__ == "__main__":

    reports = (
        generate_exercise_intelligence()
    )

    print(
        "\nEXERCISE INTELLIGENCE REPORT"
    )

    print(
        "=" * 65
    )

    for report in reports:

        print(
            f"\nExercise: "
            f"{report['exercise']}"
        )

        print(
            f"Status: "
            f"{report['status']}"
        )

        print(
            f"Performance change: "
            f"{report['change_percent']}%"
        )

        print(
            f"Stalled sessions: "
            f"{report['stalled_sessions']}"
        )

        print(
            f"Average fatigue: "
            f"{report['average_fatigue']}"
        )

        print(
            f"Average RPE: "
            f"{report['average_rpe']}"
        )

        print(
            f"Likely cause: "
            f"{report['likely_cause']}"
        )

        print(
            f"Suggestion: "
            f"{report['suggestion']}"
        )

        print(
            "-" * 65
        )