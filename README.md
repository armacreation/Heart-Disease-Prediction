# ❤️ Heart Disease Prediction Using Machine Learning

A Machine Learning web application that predicts the likelihood of heart disease based on patient health information. The application is built using Python, Scikit-learn, and Streamlit.

## 📌 About the Project

Heart Disease Prediction is a classification-based Machine Learning project designed to analyze health-related input features and estimate the likelihood of heart disease.

The application allows users to enter patient information and receive a prediction through a simple and interactive web interface.

## ✨ Features

- User-friendly Streamlit interface.
- Predicts the likelihood of heart disease.
- Uses a trained Machine Learning model.
- Applies feature scaling using StandardScaler.
- Displays prediction results and probability.
- Interactive input fields for patient information.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Model:** Logistic Regression
- **Feature Scaling:** StandardScaler
- **Web Application:** Streamlit
- **Model Saving:** Pickle

## 📂 Project Structure

```text
Heart-Disease-Prediction/
│
├── dataset/
│   └── heart.csv
│
├── app.py
├── model.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/armacreation/Heart-Disease-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Heart-Disease-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your web browser.

## 📊 Model Performance

The Machine Learning model achieved approximately **83.33% test accuracy** during evaluation.

**Note:** Model performance is based on the available dataset and test split. Predictions are estimates and should not be considered a medical diagnosis.

📸 Application Screenshot

![Heart Disease Prediction 1](screenshot1.png)

![Heart Disease Prediction 2](screenshot2.png)

## 👩‍💻 Developer

**Arma Arshad**

BS Artificial Intelligence Student

- GitHub: [@armacreation](https://github.com/armacreation)

---

⭐ If you find this project interesting, feel free to explore the repository!

*Always learning, building, and growing in Artificial Intelligence. 🚀*