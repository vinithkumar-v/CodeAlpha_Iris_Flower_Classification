# 🌸 Iris Flower Classification – AI Classifier

A Machine Learning-based web application that predicts the species of an Iris flower using its physical measurements. Built with Python, Scikit-learn and Streamlit.

## 📌 Project Overview

The Iris Flower Classification project uses machine learning algorithms to classify Iris flowers into three species based on four important measurements:

- Sepal Length (cm)
- Sepal Width (cm)
- Petal Length (cm)
- Petal Width (cm)

The application provides an interactive dashboard where users can enter flower measurements, select a classification model and obtain predictions with estimated probabilities.

## 🎯 Objectives

- Build a machine learning model for Iris flower classification.
- Compare different classification algorithms.
- Develop an interactive web application using Streamlit.
- Visualize model performance and dataset insights.
- Provide an easy-to-use flower prediction interface.

## 🌺 Iris Flower Species

The application identifies three Iris species:

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

## 🤖 Machine Learning Algorithms

The project explores three classification algorithms:

- Decision Tree Classifier
- Random Forest Classifier
- Logistic Regression

Model performance can be compared using accuracy scores and confusion matrices.

## ✨ Key Features

- Interactive Streamlit dashboard.
- Multiple machine learning model options.
- Four flower measurement inputs.
- Automatic Iris species prediction.
- Estimated prediction probabilities.
- Flower illustrations with measurement indicators.
- Species distribution visualization.
- Model accuracy comparison.
- Confusion matrix visualization.
- Prediction history.
- Download prediction history as CSV.
- Option to clear prediction history.

## 📊 Dataset

**Dataset:** Iris Flower Dataset

The dataset contains measurements of Iris flowers belonging to three different species.

**Input Features:**
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

**Target Variable:** Species

Dataset location: `dataset/Iris.csv`

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Streamlit | Web application |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## 📁 Project Structure

```text
CodeAlpha_Iris_Flower_Classification/
│
├── dataset/
│   └── Iris.csv
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vinithkumar-v/CodeAlpha_Iris_Flower_Classification.git
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Iris_Flower_Classification
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

## 📈 Model Evaluation

The project evaluates classification performance using:

- Accuracy Score
- Confusion Matrix
- Model Accuracy Comparison

These evaluation methods help compare the performance of the selected machine learning algorithms.

## 🔮 Future Enhancements

- Cross-validation for improved model evaluation.
- Online deployment of the application.
- Enhanced prediction explanations.
- Additional classification algorithms.
- Improved visualization and user experience.

## 👨‍💻 Author

**Vinith Kumar V**

B.E. – Computer Science and Engineering (Data Science)

## 🏢 Internship

Developed as part of the **CodeAlpha Data Science Internship**.

## 📜 License

This project is intended for educational and learning purposes.