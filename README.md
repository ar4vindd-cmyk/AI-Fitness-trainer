# 🏋️ AI Personal Fitness Coach

An adaptive machine learning application that learns from workout history, predicts next-session performance, detects strength plateaus, estimates fatigue, recommends training loads, and improves as more real workouts are recorded.

Unlike a static fitness calculator, this project creates a continuous personalized learning loop:

**Predict → Train → Record → Compare → Learn → Retrain**

---

## 🚀 Overview

The AI Personal Fitness Coach is an intermediate-level machine learning project designed to simulate how a real personalized training system could learn from a user's workout history.

The system begins with starter workout data so that it can make useful predictions from the beginning.

As the user completes real workouts, the application stores actual performance, compares it with previous predictions, calculates prediction errors, and periodically retrains the machine learning model.

Over time, the system becomes increasingly influenced by the user's own training history.

---

## ✨ Features

### 🔮 Next-Session Performance Prediction

Before training, the user enters:

- Exercise
- Planned weight
- Sleep hours
- Soreness
- Stress

The machine learning model then predicts:

- Expected repetitions
- Expected repetition range
- Current fatigue level
- Recent progress status

---

### 🧠 Personalized Training Recommendations

The system analyzes recovery and recent performance trends to recommend whether the user should:

- **INCREASE** the training load
- **MAINTAIN** the current training load
- **REDUCE** the training load

The application also provides:

- Recommended training weight
- Reason behind the recommendation

---

### ⏳ Pending Prediction System

Predictions are generated before the workout and stored in the database with a `PENDING` status.

The workflow is:

```text
Generate Coaching Report
        ↓
Prediction Saved as PENDING
        ↓
User Completes the Workout
        ↓
Select Original Prediction
        ↓
Record Actual Performance
        ↓
Compare Predicted vs Actual Results
        ↓
Calculate Prediction Error
        ↓
Mark Prediction as COMPLETED
```

This ensures that predictions are created before the actual outcome is known.

---

### 🛡️ Duplicate Prediction Protection

The application prevents multiple identical pending predictions for the same exercise and planned weight.

```text
First Click
→ New Prediction Created

Second Identical Click
→ Existing Pending Prediction Detected

Completed Workout
→ Prediction Marked as COMPLETED

Generate Again Later
→ New Prediction Can Be Created
```

This prevents accidental duplicate database records.

---

### 🔄 Adaptive Model Retraining

The model automatically retrains after enough new real workout data has been collected.

The application stores the number of real workouts that existed during the last successful retraining.

```text
0–4 New Real Workouts
→ No Retraining

5 New Real Workouts
→ Model Retrains
→ Retraining State Saved

Application Restarts
→ No Duplicate Retraining

5 More New Real Workouts
→ Model Retrains Again
```

The retraining state is stored permanently in the SQLite database.

This prevents unnecessary retraining when the application restarts.

---

### 📉 Plateau Detection

The system analyzes recent exercise performance and classifies each exercise as:

- **PROGRESSING**
- **STABLE**
- **PLATEAU**
- **DECLINING**
- **INSUFFICIENT DATA**

Performance is analyzed using recent changes in:

- Weight
- Repetitions
- Performance score
- Consecutive stalled sessions

---

### 🔍 Plateau Diagnosis

When progress stalls, the system investigates possible causes such as:

- High accumulated fatigue
- Excessive training intensity
- Repeated near-maximal effort
- Lack of progressive overload
- Insufficient recovery
- Adaptation to the current training pattern

The application then provides an actionable recommendation.

Examples include:

- Reduce training load
- Take a lighter recovery session
- Avoid training every set near failure
- Add repetitions
- Increase weight slightly
- Change the training stimulus

---

### 🧬 Exercise Intelligence

Each exercise receives an individual intelligence report containing:

- Performance status
- Performance change percentage
- Number of stalled sessions
- Average fatigue
- Average RPE
- Average recovery time
- Likely cause of stalled progress
- Recommended action

---

### 📊 Progress Dashboard

The Streamlit dashboard visualizes:

- Total workouts
- Real workouts
- Number of exercises
- Average fatigue
- Recent workout history
- Performance score over time
- Weight progression
- Predicted vs actual repetitions

---

## 🧠 How the System Works

```text
Starter Workout History
        ↓
Feature Engineering
        ↓
Machine Learning Model
        ↓
Next-Session Prediction
        ↓
Prediction Saved as PENDING
        ↓
User Trains
        ↓
Actual Workout Recorded
        ↓
Original Prediction Marked COMPLETED
        ↓
Predicted vs Actual Comparison
        ↓
Prediction Error Stored
        ↓
Personal Workout History Grows
        ↓
Retraining Threshold Checked
        ↓
Model Retrains After Enough New Data
        ↓
Future Predictions Become More Personalized
```

The starter dataset allows the application to make predictions immediately.

As genuine workouts are recorded, the model gradually learns from the user's personal training history.

---

## 🛠️ Tech Stack

- **Python** — Core programming language
- **Pandas** — Data processing and feature engineering
- **NumPy** — Numerical operations
- **Scikit-learn** — Machine learning pipeline
- **SQLite** — Persistent workout and prediction storage
- **Streamlit** — Interactive web dashboard
- **Joblib** — Model serialization

---

## 📂 Project Structure

```text
AI-Personal-Fitness-Coach/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
├── data/
│   └── workout_history.csv
│
├── database/
│   └── fitness_coach.db
│
├── models/
│   └── trained_model.pkl
│
└── src/
    ├── database.py
    ├── feature_engineering.py
    ├── intelligence.py
    └── ml_engine.py
```

---

## 📊 Machine Learning Features

The model uses historical and time-series features including:

### Current Session Features

- Planned weight
- Sleep hours
- Soreness
- Stress

### Previous Session Features

- Previous repetitions
- Previous weight
- Previous RPE
- Previous fatigue score

### Recent Training Features

- Average repetitions from the last three sessions
- Average weight from the last three sessions
- Average RPE from the last three sessions
- Average fatigue from the last three sessions
- Recent training volume

### Performance Features

- Days since the previous session
- Recent performance score
- Performance trend
- Historical prediction error

### Categorical Features

- Exercise type

These features allow the model to consider both physical performance and recovery conditions.

---

## 🗄️ Database Architecture

The project uses SQLite for persistent data storage.

### Workouts Table

Stores:

- Workout date
- Exercise
- Weight
- Sets
- Repetitions
- RPE
- Sleep
- Soreness
- Stress
- Fatigue score
- Training volume
- Predicted repetitions
- Predicted weight
- Prediction error
- Data source

The system distinguishes between:

```text
starter
```

and:

```text
real
```

workout data.

---

### Predictions Table

Stores:

- Prediction creation time
- Exercise
- Planned weight
- Predicted repetitions
- Expected repetition range
- Fatigue level
- Progress status
- Load recommendation
- Recommended weight
- Prediction status
- Completion time

Prediction lifecycle:

```text
PENDING → COMPLETED
```

---

### Application Metadata Table

Stores internal application state such as:

```text
last_retrained_count
```

This allows the application to remember the last successful retraining point even after the program is restarted.

---

## 🔁 Personalized Learning Loop

The core feature of the project is the continuous learning loop.

### Step 1 — Predict

The model analyzes historical training data and current recovery information.

### Step 2 — Save

The prediction is stored before the workout.

### Step 3 — Train

The user completes the actual workout.

### Step 4 — Record

Actual performance is stored in the database.

### Step 5 — Compare

The system compares predicted repetitions with actual repetitions.

### Step 6 — Learn

Prediction error becomes part of future training history.

### Step 7 — Retrain

After enough new real workouts are collected, the model automatically retrains.

---

## ▶️ Running the Project

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

---

### 2. Enter the Project Folder

```bash
cd AI-Personal-Fitness-Coach
```

---

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

---

### 4. Activate the Virtual Environment

#### Windows

```bash
venv\Scripts\activate
```

#### macOS / Linux

```bash
source venv/bin/activate
```

---

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 6. Initialize the Database

```bash
python src/database.py
```

---

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🎯 Skills Demonstrated

This project demonstrates practical experience with:

- Supervised machine learning
- Regression
- Time-series feature engineering
- Personalized machine learning systems
- Historical feature generation
- Model prediction pipelines
- Prediction error tracking
- Automated model retraining
- Persistent retraining state
- SQLite database design
- Stateful application architecture
- Data pipelines
- Progress analysis
- Plateau detection
- Fatigue estimation
- Streamlit dashboard development
- Machine learning lifecycle design

---

## 💡 What Makes This Project Different?

Many beginner machine learning projects follow this pattern:

```text
Load Dataset
→ Train Model
→ Show Accuracy
→ End
```

This project follows a complete application lifecycle:

```text
Historical Data
→ Prediction
→ Real User Action
→ Actual Result
→ Error Measurement
→ Persistent Storage
→ New Training Data
→ Model Retraining
→ Improved Future Predictions
```

The goal is not only to make predictions, but to build a system that continuously learns from new user behavior.

---

## 🚀 Possible Future Improvements

Future versions could include:

- Multi-user authentication
- User-specific accounts
- Cloud database support
- Exercise-specific machine learning models
- Advanced model performance monitoring
- REST API
- Mobile application
- Wearable device integration
- Heart-rate data
- Nutrition tracking
- Advanced recovery scoring
- Workout program generation

---

## ⚠️ Disclaimer

This project is an educational machine learning application.

It is not a substitute for professional medical advice, physiotherapy, injury diagnosis, or guidance from a qualified personal trainer.

Training recommendations should be used as informational support only.

---

## 👨‍💻 Author

Built as an intermediate machine learning portfolio project focused on:

- Adaptive prediction
- Personalized intelligence
- Continuous learning
- Workout performance analysis
- Practical machine learning system design

---

## 📄 License

This project is licensed under the MIT License.