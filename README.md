Mine Subsidence Monitoring and Future Deformation Prediction

Overview

This project develops an AI-powered mine subsidence monitoring and early-warning system.

The system combines:

- Historical mine deformation data
- InSAR deformation measurements
- ERA5 environmental data
- Mine/GIS information
- Temporal feature engineering
- XGBoost machine learning
- ESP32-based real-time sensor measurements
- Future deformation prediction
- Subsidence risk analysis
- Real-time alerts and dashboard monitoring

The goal is to predict future ground deformation and provide an early indication of potential subsidence risk.

---

Project Architecture

Historical InSAR Data
        +
ERA5 Environmental Data
        +
Mine/GIS Data
        ↓
Data Cleaning
        ↓
Exploratory Data Analysis
        ↓
Future Deformation Target Creation
        ↓
Temporal Feature Engineering
        ↓
Time-Based Train/Test Split
        ↓
XGBoost Model
        ↓
Future Deformation Prediction
        ↓
Risk Analysis
        ↓
LOW / MODERATE / HIGH / CRITICAL

For the final real-time system:

ESP32 Sensor Node
        ↓
7 Real-Time Sensor Measurements
        ↓
Wireless Communication
        ↓
Backend API
        +
Historical / Environmental Information
        ↓
20-Feature Input
        ↓
XGBoost
        ↓
Future Deformation
        ↓
Risk Analysis
        ↓
Alert + Dashboard

---

Current Machine Learning Pipeline

The current XGBoost model is trained using 13 features:

latitude
longitude
deformation
deformation_lag_1
deformation_lag_2
deformation_lag_3
deformation_change
deformation_rate
rolling_mean_3
rolling_std_3
temperature_C
precipitation_mm
distance_to_mine_km

Target

future_deformation

The target represents the deformation observed at a future time for the same spatial location.

---

Temporal Features

The model uses historical deformation behavior to understand how ground movement changes over time.

Lag Features

deformation_lag_1
deformation_lag_2
deformation_lag_3

These represent previous deformation observations.

Deformation Change

deformation_change =
current deformation - previous deformation

Deformation Rate

The deformation change is divided by the elapsed time between observations.

Rolling Features

rolling_mean_3
rolling_std_3

These capture recent deformation behavior and variability.

---

Dataset

The final historical dataset contains approximately 50 million observations.

Important columns include:

timestamp
latitude
longitude
deformation
temperature_C
precipitation_mm
distance_to_mine_km
future_deformation
deformation_lag_1

The data is split chronologically rather than randomly.

Training Period

2017-07-20 → 2020-12-31

Testing Period

2021-01-12 → 2021-12-13

This prevents future information from being used to train the model.

---

XGBoost Model

The project uses XGBoost regression to predict future deformation.

The trained model is saved as:

dataset/final/xgboost_temporal_deformation_model.json

The model currently uses temporal deformation information together with environmental and spatial features.

---

Model Performance

The current temporal XGBoost model achieved:

MAE  : 0.006684
RMSE : 0.014779
R²   : 0.969037

Additional validation results:

Within ±0.01 deformation : 83.37%
Within ±0.02 deformation : 95.76%
Maximum absolute error   : 0.373641

Extreme deformation performance:

Extreme threshold : -0.182205
Extreme MAE       : 0.030302
Extreme RMSE      : 0.056886

These metrics are based on the current sampled evaluation and should be treated as model-validation results, not as a guarantee of real-world safety performance.

---

Feature Importance

The current model identified the strongest predictive features as:

deformation          0.684224
deformation_lag_1    0.297155
rolling_mean_3       0.009556
rolling_std_3        0.001646
deformation_change   0.001359

This indicates that recent deformation history is currently much more influential than the environmental features in the trained model.

---

Risk Analysis

After predicting future deformation, the system converts the prediction into a risk category.

Future deformation
        ↓
Risk classification
        ↓
LOW
MODERATE
HIGH
CRITICAL

The system also generates a recommendation for each risk level.

Example:

LOW
Normal monitoring.

MODERATE
Increase monitoring frequency and inspect the affected area.

HIGH
Immediate field inspection recommended and increase sensor monitoring.

CRITICAL
Critical subsidence risk. Issue warning and perform immediate safety assessment.

The risk thresholds are currently provisional and should be calibrated using domain knowledge and real field observations before operational safety decisions are made.

---

ESP32 Real-Time Monitoring

The final system is intended to integrate ESP32 sensor nodes.

The planned seven sensor measurements are:

tilt_x
tilt_y
acceleration_magnitude
vibration_rms
displacement
displacement_rate
soil_moisture

These measurements provide real-time information about physical conditions at the monitoring location.

---

Final 20-Feature Model

Once sufficient real ESP32 measurements have been collected and synchronized with historical deformation observations, the project can create a final dataset containing:

Existing 13 features

latitude
longitude
deformation
deformation_lag_1
deformation_lag_2
deformation_lag_3
deformation_change
deformation_rate
rolling_mean_3
rolling_std_3
temperature_C
precipitation_mm
distance_to_mine_km

ESP32 7 features

tilt_x
tilt_y
acceleration_magnitude
vibration_rms
displacement
displacement_rate
soil_moisture

Total:

13 + 7 = 20 features

A new XGBoost model can then be trained using these 20 features.

Important: real synchronized sensor measurements are required. The seven sensor values should not be artificially generated just to train the model.

---

Live Prediction Architecture

After the final model is trained:

ESP32 Sensor Node
       ↓
7 Sensor Readings
       ↓
Wireless Network
       ↓
Backend API
       ↓
Historical + Environmental Information
       ↓
Feature Preparation
       ↓
20 Features
       ↓
XGBoost
       ↓
Future Deformation Prediction
       ↓
Risk Analysis
       ↓
Risk Level
       ↓
Alert / Dashboard

The model is not retrained for every incoming sensor reading.

During live operation:

sensor reading → prediction → risk → alert

Model retraining happens periodically when sufficient new synchronized and labeled data has been collected.

---

Backend

The backend will provide an API for prediction.

Planned technology:

FastAPI
Python
XGBoost
Pandas
NumPy

Example endpoint:

POST /predict

The backend loads the trained XGBoost model and returns:

future_deformation
risk_level
recommendation

---

Frontend

The final dashboard can display:

- Current sensor readings
- Current location
- Predicted future deformation
- Risk level
- Risk score
- Recommendations
- Historical deformation
- Prediction trends
- Sensor status
- Alerts
- Monitoring locations

Possible frontend technology:

React

---

Project Structure

Deformation/
│
├── dataset/
│   └── final/
│       ├── training_dataset.csv
│       ├── train.csv
│       ├── test.csv
│       ├── xgboost_temporal_deformation_model.json
│       ├── temporal_predictions.csv
│       ├── risk_analysis.csv
│       ├── risk_summary.txt
│       ├── EDA_plots/
│       └── model_validation/
│
├── src/
│   ├── data_processing.py
│   ├── create_future_target.py
│   ├── cleaning_dataset.py
│   ├── eda.py
│   ├── test_train_split.py
│   ├── temporal_xgboost.py
│   └── risk_analysis.py
│
├── backend/
│   └── app.py
│
├── frontend/
│
├── .venv/
│
├── .gitignore
└── README.md

File names may change as the project evolves.

---

Installation

Create and activate the virtual environment:

python -m venv .venv

Windows:

.venv\Scripts\activate

Install required libraries:

python -m pip install pandas numpy scikit-learn xgboost matplotlib fastapi uvicorn

---

Running the ML Pipeline

The general workflow is:

1. Prepare historical dataset
2. Clean dataset
3. Perform EDA
4. Create future deformation target
5. Create temporal features
6. Perform time-based train/test split
7. Train XGBoost
8. Validate model
9. Perform risk analysis

---

Running the Backend

From the project root:

uvicorn backend.app:app --reload

Open:

http://127.0.0.1:8000/docs

FastAPI provides an interactive API testing interface.

---

Important Design Principle

The innovation of this project is not XGBoost alone.

The complete solution combines:

Real mine deformation data
        +
Feature engineering
        +
Machine learning
        +
ESP32 sensing
        +
Wireless communication
        +
Real-time monitoring
        +
Risk analysis
        +
Early warning

This makes the project a complete AI-assisted mine subsidence monitoring and early-warning system rather than simply an ML prediction model.

---

Future Improvements

Future development includes:

1. Integrate ESP32 sensor hardware.
2. Collect real sensor measurements.
3. Synchronize sensor measurements with deformation data.
4. Create the final 20-feature dataset.
5. Retrain XGBoost using the 20 features.
6. Validate the final model on unseen time periods.
7. Connect the model to FastAPI.
8. Connect ESP32 to the backend.
9. Build the monitoring dashboard.
10. Implement real-time alerts.
11. Calibrate risk thresholds using domain/field data.
12. Evaluate the system continuously using new field observations.

---

Disclaimer

This system is a research/prototype early-warning system. Model predictions and risk categories should not be treated as a substitute for professional geological, mining, structural, or safety assessment. Real-world deployment requires field validation, sensor calibration, appropriate communication reliability, and domain-expert verification.