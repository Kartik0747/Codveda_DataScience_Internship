import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Setup File Path
folder_path = os.path.dirname(os.path.abspath(__file__))
file_name = '4) house Prediction Data Set.csv'
file_path = os.path.join(folder_path, file_name)

try:
    # 2. Load Dataset
    # This dataset doesn't have headers, so we define them based on standard Boston Housing specs
    column_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT', 'PRICE']
    
    # Using sep=r"\s+" because the file uses spaces as delimiters instead of commas
    df = pd.read_csv(file_path, header=None, sep=r"\s+", names=column_names)
    print("Level 3: House Prediction Dataset loaded successfully!")

    # 3. Basic Visualization
    # Let's see the distribution of house prices
    plt.figure(figsize=(10, 6))
    sns.histplot(df['PRICE'], kde=True, color='teal')
    plt.title('Distribution of House Prices')
    plt.xlabel('Price ($1000s)')
    plt.show()

    # 4. Data Splitting
    # X = Features (all columns except Price), y = Target (Price)
    X = df.drop('PRICE', axis=1)
    y = df['PRICE']

    # Split data: 80% for training and 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Model Training (Linear Regression)
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 6. Model Evaluation
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Level 3: Final Project Evaluation ---")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Model Accuracy (R2 Score): {r2 * 100:.2f}%")

    # 7. Visualizing Predictions
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, color='orange')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted House Prices")
    plt.show()

except Exception as e:
    print(f"An error occurred: {e}")