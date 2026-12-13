# 🌍 Impact of Air Pollution on Health

## 📌 Project Overview

A Streamlit web application that predicts a **Health Impact Score** from air quality, environmental and health-related parameters, using a scikit-learn Linear Regression pipeline.

## ❓ Problem Statement

Air pollution significantly affects human health, and its effects vary with pollutant levels, environmental conditions and health factors. Estimating the impact of many parameters together is difficult to do manually.

## 🎯 Objectives

- Build a regression model to predict the Health Impact Score.
- Let users enter parameters through a simple web interface.
- Give quick predictions without retraining the model.
- Demonstrate machine learning on environmental and health data.

## 📂 Dataset Description

**File:** `cleaned_air_quality_health_impact_data.csv`

| Feature | Description |
|---|---|
| `AQI` | Air Quality Index |
| `PM10` | Particulate matter (up to 10 µm) |
| `PM2.5` | Fine particulate matter (up to 2.5 µm) |
| `NO2` | Nitrogen dioxide |
| `SO2` | Sulfur dioxide |
| `O3` | Ozone |
| `Temperature` | Environmental temperature |
| `Humidity` | Relative humidity |
| `Wind Speed` | Wind speed |
| `Respiratory Cases` | Number of respiratory cases |
| `Cardiovascular Cases` | Number of cardiovascular cases |
| `Hospital Admissions` | Number of hospital admissions |
| `Health Impact Class` | Health impact classification |

**Target variable:** `Health Impact Score`

## 📥 Data Collection

The project uses historical air quality and health impact data stored in CSV format.

## 🧹 Data Cleaning and Preprocessing

The cleaned dataset is loaded, and the required environmental and health-related input features are prepared for model training.

## 📊 Exploratory Data Analysis (EDA)

The analysis focuses on these relationships:

- Higher pollutant levels can be associated with increased health risks.
- PM2.5 and PM10 are important indicators of particulate pollution.
- NO₂, SO₂ and O₃ contribute to overall air quality.
- Temperature, humidity and wind speed can influence pollution conditions.
- Respiratory and cardiovascular cases add information about health impact.

## ⚙️ Feature Engineering

The model uses the 13 input features listed in the dataset description, covering pollutants, weather conditions and health indicators.

## 🤖 Model Building

1. Load the cleaned dataset.
2. Prepare the input features.
3. Train a `LinearRegression` model in a scikit-learn pipeline.
4. Save the pipeline as `air_quality_health_model.pkl`.
5. Load it in `app.py` and call `model.predict()` on user input.

## 📏 Model Evaluation

Performance metrics such as MAE, MSE, RMSE and R² are not yet reported. Adding them is a planned improvement.

## 📈 Results and Findings

The application displays the predicted Health Impact Score for the values a user enters. The Linear Regression pipeline provides a fast and interpretable baseline.

## ✅ Conclusion

This project shows how machine learning can generate insights from environmental and health data through an interactive web application.

> ⚠️ This project is for educational and demonstration purposes only. Its predictions are not medical diagnoses or professional healthcare advice.

## 🔮 Future Improvements

- Compare models such as Random Forest and XGBoost.
- Tune hyperparameters and report performance metrics.
- Add interactive air quality visualizations.
- Add real-time AQI data and location-based analysis.
- Add prediction history and downloadable reports.
- Deploy on Streamlit Community Cloud.

## 🛠️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| 🐍 Python 3 | Programming language |
| 🎈 Streamlit | Web application interface |
| 🐼 pandas, NumPy | Data handling |
| 🤖 scikit-learn | Linear Regression pipeline |
| 🥒 pickle | Saving and loading the model |

## 📁 Project Folder Structure

```text
impact-of-air-pollution-on-health/
├── app.py                                      # Streamlit application
├── cleaned_air_quality_health_impact_data.csv  # Dataset
├── air_quality_health_model.pkl                # Trained model
├── requirements.txt                            # Dependencies
├── README.md                                   # Documentation
└── .gitignore                                  # Git ignored files
```

## 💻 Installation and Setup

You need Python 3 and Git.

```bash
git clone https://github.com/sanikadshinde264/impact-of-air-pollution-on-health.git
cd impact-of-air-pollution-on-health
pip install -r requirements.txt
```

## ▶️ How to Run the Project

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## 👩‍💻 Author

**Sanika Shinde**

- 📧 **Email:** [sanikadeepakshinde@gmail.com](mailto:sanikadeepakshinde@gmail.com)
- 💼 **LinkedIn:** [linkedin.com/in/sanikadshinde264](https://www.linkedin.com/in/sanikadshinde264)
- 🐙 **GitHub:** [github.com/sanikadshinde264](https://github.com/sanikadshinde264)

---

⭐ Thank you for visiting my repository!
