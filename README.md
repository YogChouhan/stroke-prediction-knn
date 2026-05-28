# Stroke Prediction using K-Nearest Neighbors (KNN) 🧠📊

**Authors:** Yog Chouhan & Dhanya Adhvaryu  
**Dataset:** Stroke Prediction Dataset (Kaggle)

A Machine Learning project that predicts the likelihood of stroke occurrence using patient healthcare data. The project focuses on data preprocessing, exploratory data analysis (EDA), handling class imbalance using SMOTE, and implementing a distance-weighted K-Nearest Neighbors (KNN) classifier.

---

## 📌 Key Features

### 🔹 Data Preprocessing
- Handled missing BMI values using conditional mean imputation  
- Treated missing categorical values using grouped mode imputation  
- Cleaned invalid and unknown data entries  

### 🔹 Exploratory Data Analysis (EDA)
- Age and BMI analysis by stroke occurrence  
- Scatter plots for glucose level relationships  
- Stroke distribution visualizations  
- Correlation heatmaps for numerical features  

### 🔹 Machine Learning Pipeline
- One-hot encoding for categorical variables  
- Feature scaling using `StandardScaler`  
- Class imbalance handling using **SMOTE**  
- Distance-weighted **KNN Classification** with `n_neighbors = 5`  

---

## 🛠️ Technologies Used

- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  
- Imbalanced-learn (`imblearn`)  

---

## 📂 Project Structure

```bash
stroke-prediction-knn/
│
├── dataset.csv
└── main.py
```

---

## ⚙️ Installation & Setup

Clone the repository:

```bash
git clone https://github.com/YogChouhan/stroke-prediction-knn.git
```

Open the project folder:

```bash
cd stroke-prediction-knn
```

Install required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

Run the project:

```bash
python main.py
```

---

## 📈 Model Evaluation

The model is evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-Score  

The project also generates EDA visualizations and statistical insights for better understanding of the dataset.

---

## 🌟 Future Improvements

- 🚀 Compare with advanced ML algorithms  
- 🌐 Deploy as a web application  
- 🧪 Hyperparameter tuning for improved accuracy  

---

## 👨‍💻 Authors

- Yog Chouhan  
- Dhanya Adhvaryu  
