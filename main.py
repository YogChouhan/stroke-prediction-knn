# Coders: Yog Chouhan & Dhanya Adhvaryu
# Date: 01-04-2026
# Project Name: ML for Stroke Dataset (Kaggle)
# Dataset source: Kaggle

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


df = pd.read_csv("dataset.csv")

df = df.drop(columns=["id"])
df = df.dropna(how="all")
df['smoking_status'] = df['smoking_status'].replace({"Unknown": pd.NA})

# Fill numerical NAs (BMI)
mean_no_stroke = df[df['stroke'] == 0]['bmi'].mean()
mean_stroke = df[df['stroke'] == 1]['bmi'].mean()
df.loc[(df['stroke'] == 0) & (df['bmi'].isnull()), 'bmi'] = mean_no_stroke
df.loc[(df['stroke'] == 1) & (df['bmi'].isnull()), 'bmi'] = mean_stroke

# Fill categorical NAs (Smoking Status)
mode_no_stroke = df[df['stroke'] == 0]['smoking_status'].mode()[0]
mode_stroke = df[df['stroke'] == 1]['smoking_status'].mode()[0]
df.loc[(df['stroke'] == 0) & (df['smoking_status'].isnull()), 'smoking_status'] = mode_no_stroke
df.loc[(df['stroke'] == 1) & (df['smoking_status'].isnull()), 'smoking_status'] = mode_stroke

print("--------------------------------------- STATISTICAL DATA ---------------------------------------\n")
exp_a_stats = df.describe()
mode_stats = df.select_dtypes(include=['number']).mode().iloc[0]
exp_a_stats.loc['mode'] = mode_stats

variance_stats = df.select_dtypes(include=['number']).var()
exp_a_stats.loc['variance'] = variance_stats

print(exp_a_stats)

print("\n---------------------------------- GRAPHICAL REPRESENTATIONS ----------------------------------\n")
print("Generating Custom Color Data Dashboards...")

sns.set_theme(style="whitegrid")
custom_palette = {0: 'limegreen', 1: 'red'}

# --- FIGURE 1: The First 3 Graphs ---
fig1, axes1 = plt.subplots(1, 3, figsize=(20, 6))
fig1.suptitle('Stroke Prediction Data Analysis - Part 1', fontsize=22, fontweight='bold')

sns.histplot(data=df, x='age', hue='stroke', kde=True, palette=custom_palette, ax=axes1[0])
axes1[0].set_title('Age Distribution by Stroke', fontsize=14)

sns.scatterplot(data=df, x='age', y='avg_glucose_level', hue='stroke', 
                palette=custom_palette, s=7, alpha=0.9, linewidth=0, ax=axes1[1])
axes1[1].set_title('Age vs. Average Glucose Level', fontsize=14)

age_bmi = df.groupby('age')['bmi'].mean().reset_index()
sns.lineplot(data=age_bmi, x='age', y='bmi', color='m', linewidth=1.2, ax=axes1[2])
axes1[2].set_title('Average BMI Progression by Age', fontsize=14)

fig1.tight_layout(pad=2.0, rect=[0, 0, 1, 0.93])


# --- FIGURE 2: The Next 3 Graphs ---
fig2, axes2 = plt.subplots(1, 3, figsize=(20, 6))
fig2.suptitle('Stroke Prediction Data Analysis - Part 2', fontsize=22, fontweight='bold')

sns.boxplot(data=df, x='stroke', y='bmi', hue='stroke', palette=custom_palette, legend=False, ax=axes2[0])
axes2[0].set_title('BMI Distribution vs. Stroke', fontsize=14)

sns.countplot(data=df, x='smoking_status', hue='stroke', palette=custom_palette, ax=axes2[1])
axes2[1].set_title('Stroke Count by Smoking Status', fontsize=14)

correlation_matrix = df.select_dtypes(include=['number']).corr()
sns.heatmap(correlation_matrix, annot=True, cmap='Greens', fmt='.2f', linewidths=0.5, ax=axes2[2])
axes2[2].set_title('Numerical Correlation Heatmap', fontsize=14)
axes2[2].tick_params(axis='x', rotation=90)

fig2.tight_layout(pad=2.0, rect=[0, 0, 1, 0.93])

# Show both figures
plt.show()

print()
print("----------------------------------- MACHINE LEARNING (KNN) ------------------------------------")

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop('stroke', axis=1)
y = df_encoded['stroke']

# 1. Split the data first
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# 2. Apply SMOTE only to the training data to balance the classes
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# 3. Scale the newly balanced training data, and apply the same scale to test data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# 4. Train KNN on the SMOTEd and Scaled data using distance weights
knn = KNeighborsClassifier(n_neighbors=5, weights='distance') 
knn.fit(X_train_scaled, y_train_smote)

# 5. Predict on the test data
y_pred = knn.predict(X_test_scaled)

print("Model Performance Metrics:")
print(f"\tAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"\tPrecision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"\tRecall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
print(f"\tF1-Score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")