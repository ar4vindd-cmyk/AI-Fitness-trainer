import sys
import os
from datetime import date

import pandas as pd
import streamlit as st


# ================================================================
# ALLOW IMPORTS FROM SRC
# ================================================================

sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "src",
    )
)


# ================================================================
# IMPORT PROJECT FUNCTIONS
# ================================================================

from database import (
    load_all_workouts,
    save_prediction,
    load_pending_predictions,
    complete_prediction,
    save_workout,
    should_retrain_model,
    update_last_retrained_count,
)

from intelligence import (
    generate_coaching_report,
    generate_exercise_intelligence,
)

from ml_engine import train_model


# ================================================================
# PAGE CONFIGURATION
# ================================================================

st.set_page_config(
    page_title="AI Personal Fitness Coach",
    page_icon="🏋️",
    layout="wide",
)


# ================================================================
# LOAD DATA
# ================================================================

def get_workout_data():

    data = load_all_workouts()

    data["date"] = pd.to_datetime(
        data["date"]
    )

    return data


workout_data = get_workout_data()


# ================================================================
# SIDEBAR
# ================================================================

st.sidebar.title(
    "AI Fitness Coach"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Next Session Coach",
        "Log Workout",
        "Progress Analysis",
        "Exercise Intelligence",
    ],
)


# ================================================================
# APP TITLE
# ================================================================

st.title(
    "🏋️ AI Personal Fitness Coach"
)

st.caption(
    "Personalized workout intelligence "
    "that learns from training history."
)


# ================================================================
# OVERVIEW PAGE
# ================================================================

if page == "Overview":

    st.header(
        "Training Overview"
    )

    total_workouts = len(
        workout_data
    )

    real_workouts = len(
        workout_data[
            workout_data["data_source"]
            == "real"
        ]
    )

    total_exercises = (
        workout_data["exercise"]
        .nunique()
    )

    average_fatigue = (
        workout_data["fatigue_score"]
        .mean()
    )

    column1, column2, column3, column4 = (
        st.columns(4)
    )

    column1.metric(
        "Total Workouts",
        total_workouts,
    )

    column2.metric(
        "Real Workouts",
        real_workouts,
    )

    column3.metric(
        "Exercises",
        total_exercises,
    )

    column4.metric(
        "Average Fatigue",
        round(
            average_fatigue,
            2,
        ),
    )

    st.divider()

    st.subheader(
        "Recent Workouts"
    )

    recent_workouts = (
        workout_data
        .sort_values(
            "date",
            ascending=False,
        )
        .head(10)
    )

    st.dataframe(
        recent_workouts[
            [
                "date",
                "exercise",
                "weight_kg",
                "sets",
                "reps",
                "rpe",
                "data_source",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


# ================================================================
# NEXT SESSION COACH
# ================================================================

elif page == "Next Session Coach":

    st.header(
        "Next Session Coach"
    )

    st.write(
        "Enter your current recovery "
        "information before training."
    )

    exercises = sorted(
        workout_data["exercise"]
        .unique()
    )

    exercise = st.selectbox(
        "Exercise",
        exercises,
    )

    exercise_history = (
        workout_data[
            workout_data["exercise"]
            == exercise
        ]
        .sort_values("date")
    )

    latest_session = (
        exercise_history.iloc[-1]
    )

    column1, column2 = (
        st.columns(2)
    )

    with column1:

        planned_weight = st.number_input(
            "Planned Weight (kg)",
            min_value=1.0,
            value=float(
                latest_session[
                    "weight_kg"
                ]
            ),
            step=2.5,
        )

        sleep_hours = st.slider(
            "Sleep Hours",
            min_value=0.0,
            max_value=12.0,
            value=7.0,
            step=0.5,
        )

    with column2:

        soreness = st.slider(
            "Soreness",
            min_value=1,
            max_value=10,
            value=4,
        )

        stress = st.slider(
            "Stress",
            min_value=1,
            max_value=10,
            value=4,
        )

    if st.button(
        "Generate Coaching Report",
        type="primary",
    ):

        try:

            report = generate_coaching_report(
                exercise=exercise,
                planned_weight=planned_weight,
                sleep_hours=sleep_hours,
                soreness=soreness,
                stress=stress,
            )

            # --------------------------------
            # SAVE WITH DUPLICATE PROTECTION
            # --------------------------------

            save_result = save_prediction(
                report
            )

            prediction_id = save_result[
                "prediction_id"
            ]

            if save_result["created"]:

                st.success(
                    f"Analysis complete. "
                    f"Prediction #{prediction_id} "
                    f"saved as PENDING."
                )

            else:

                st.warning(
                    f"Prediction #{prediction_id} "
                    f"is already pending for this "
                    f"exercise and planned weight."
                )

            # --------------------------------
            # DISPLAY PREDICTION
            # --------------------------------

            metric1, metric2, metric3, metric4 = (
                st.columns(4)
            )

            metric1.metric(
                "Predicted Reps",
                report[
                    "predicted_reps"
                ],
            )

            metric2.metric(
                "Expected Range",
                report[
                    "expected_rep_range"
                ],
            )

            metric3.metric(
                "Fatigue",
                report[
                    "fatigue_level"
                ],
            )

            metric4.metric(
                "Progress",
                report[
                    "progress_status"
                ],
            )

            st.divider()

            st.subheader(
                "Training Recommendation"
            )

            st.write(
                f"### {report['load_action']}"
            )

            st.write(
                f"Recommended weight: "
                f"**{report['recommended_weight']} kg**"
            )

            st.info(
                report["reason"]
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ================================================================
# LOG WORKOUT
# ================================================================

elif page == "Log Workout":

    st.header(
        "Log Completed Workout"
    )

    pending_predictions = (
        load_pending_predictions()
    )

    if pending_predictions.empty:

        st.info(
            "No pending predictions found. "
            "Generate a coaching report "
            "before training."
        )

    else:

        prediction_options = {}

        for _, row in (
            pending_predictions.iterrows()
        ):

            label = (
                f"#{int(row['id'])} | "
                f"{row['exercise']} | "
                f"{row['planned_weight']} kg | "
                f"Predicted "
                f"{row['predicted_reps']} reps"
            )

            prediction_options[
                label
            ] = int(
                row["id"]
            )

        selected_label = st.selectbox(
            "Select the workout prediction "
            "you completed",
            list(
                prediction_options.keys()
            ),
        )

        selected_prediction_id = (
            prediction_options[
                selected_label
            ]
        )

        selected_prediction = (
            pending_predictions[
                pending_predictions["id"]
                == selected_prediction_id
            ]
            .iloc[0]
        )

        st.info(
            f"Original prediction: "
            f"{selected_prediction['exercise']} — "
            f"{selected_prediction['planned_weight']} kg × "
            f"{selected_prediction['predicted_reps']} reps"
        )

        with st.form(
            "completed_workout_form"
        ):

            workout_date = st.date_input(
                "Workout Date",
                value=date.today(),
            )

            actual_weight = st.number_input(
                "Actual Weight (kg)",
                min_value=1.0,
                value=float(
                    selected_prediction[
                        "planned_weight"
                    ]
                ),
                step=2.5,
            )

            sets = st.number_input(
                "Sets",
                min_value=1,
                max_value=20,
                value=3,
            )

            actual_reps = st.number_input(
                "Actual Reps",
                min_value=1,
                max_value=100,
                value=int(
                    round(
                        selected_prediction[
                            "predicted_reps"
                        ]
                    )
                ),
            )

            rpe = st.slider(
                "RPE",
                min_value=1.0,
                max_value=10.0,
                value=8.0,
                step=0.5,
            )

            sleep_hours = st.slider(
                "Sleep Hours",
                min_value=0.0,
                max_value=12.0,
                value=7.0,
                step=0.5,
            )

            soreness = st.slider(
                "Soreness",
                min_value=1,
                max_value=10,
                value=4,
            )

            stress = st.slider(
                "Stress",
                min_value=1,
                max_value=10,
                value=4,
            )

            submitted = (
                st.form_submit_button(
                    "Complete Workout",
                    type="primary",
                )
            )

        if submitted:

            try:

                predicted_reps = float(
                    selected_prediction[
                        "predicted_reps"
                    ]
                )

                fatigue_score = (
                    (10 - sleep_hours) * 0.30
                    + soreness * 0.35
                    + stress * 0.25
                )

                training_volume = (
                    actual_weight
                    * actual_reps
                    * int(sets)
                )

                # --------------------------------
                # SAVE COMPLETED WORKOUT
                # --------------------------------

                save_workout(
                    date=str(
                        workout_date
                    ),

                    exercise=(
                        selected_prediction[
                            "exercise"
                        ]
                    ),

                    weight_kg=(
                        actual_weight
                    ),

                    sets=int(
                        sets
                    ),

                    reps=int(
                        actual_reps
                    ),

                    rpe=rpe,

                    sleep_hours=(
                        sleep_hours
                    ),

                    soreness=soreness,

                    stress=stress,

                    fatigue_score=round(
                        fatigue_score,
                        2,
                    ),

                    training_volume=(
                        training_volume
                    ),

                    predicted_reps=(
                        predicted_reps
                    ),

                    predicted_weight=float(
                        selected_prediction[
                            "planned_weight"
                        ]
                    ),
                )

                # --------------------------------
                # COMPLETE ORIGINAL PREDICTION
                # --------------------------------

                complete_prediction(
                    selected_prediction_id
                )

                prediction_error = abs(
                    actual_reps
                    - predicted_reps
                )

                # --------------------------------
                # RELIABLE RETRAINING CHECK
                # --------------------------------

                retraining_status = (
                    should_retrain_model(
                        retraining_interval=5
                    )
                )

                retrained = False

                if retraining_status[
                    "should_retrain"
                ]:

                    # Train first.
                    # Only update metadata if
                    # training succeeds.

                    train_model()

                    update_last_retrained_count(
                        retraining_status[
                            "real_workout_count"
                        ]
                    )

                    retrained = True

                # --------------------------------
                # DISPLAY RESULT
                # --------------------------------

                st.success(
                    "Workout completed and "
                    "linked to its original "
                    "prediction."
                )

                column1, column2, column3 = (
                    st.columns(3)
                )

                column1.metric(
                    "Predicted Reps",
                    predicted_reps,
                )

                column2.metric(
                    "Actual Reps",
                    actual_reps,
                )

                column3.metric(
                    "Prediction Error",
                    round(
                        prediction_error,
                        2,
                    ),
                )

                if retrained:

                    st.success(
                        "Five new real workouts "
                        "have been recorded. "
                        "The model was retrained "
                        "successfully."
                    )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not complete workout: "
                    f"{error}"
                )


# ================================================================
# PROGRESS ANALYSIS
# ================================================================

elif page == "Progress Analysis":

    st.header(
        "Progress Analysis"
    )

    exercises = sorted(
        workout_data["exercise"]
        .unique()
    )

    selected_exercise = st.selectbox(
        "Select Exercise",
        exercises,
    )

    exercise_data = (
        workout_data[
            workout_data["exercise"]
            == selected_exercise
        ]
        .sort_values("date")
        .copy()
    )

    exercise_data[
        "performance_score"
    ] = (
        exercise_data["weight_kg"]
        * exercise_data["reps"]
    )

    st.subheader(
        "Performance Score"
    )

    st.line_chart(
        exercise_data.set_index(
            "date"
        )[
            "performance_score"
        ]
    )

    st.subheader(
        "Weight Progress"
    )

    st.line_chart(
        exercise_data.set_index(
            "date"
        )[
            "weight_kg"
        ]
    )

    real_predictions = (
        exercise_data[
            exercise_data[
                "predicted_reps"
            ].notna()
        ]
    )

    if not real_predictions.empty:

        st.subheader(
            "Predicted vs Actual Reps"
        )

        comparison_data = (
            real_predictions[
                [
                    "date",
                    "reps",
                    "predicted_reps",
                ]
            ]
            .set_index(
                "date"
            )
            .rename(
                columns={
                    "reps":
                        "Actual Reps",

                    "predicted_reps":
                        "Predicted Reps",
                }
            )
        )

        st.line_chart(
            comparison_data
        )

    else:

        st.info(
            "More real workouts are needed "
            "for prediction comparison."
        )


# ================================================================
# EXERCISE INTELLIGENCE
# ================================================================

elif page == "Exercise Intelligence":

    st.header(
        "Exercise Intelligence"
    )

    reports = (
        generate_exercise_intelligence()
    )

    for report in reports:

        with st.expander(
            f"{report['exercise']} — "
            f"{report['status']}"
        ):

            column1, column2, column3 = (
                st.columns(3)
            )

            column1.metric(
                "Performance Change",
                f"{report['change_percent']}%",
            )

            column2.metric(
                "Stalled Sessions",
                report[
                    "stalled_sessions"
                ],
            )

            column3.metric(
                "Average RPE",
                report[
                    "average_rpe"
                ],
            )

            st.write(
                f"**Likely cause:** "
                f"{report['likely_cause']}"
            )

            st.info(
                report["suggestion"]
            )