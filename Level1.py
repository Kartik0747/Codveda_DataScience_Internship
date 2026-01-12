import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder

# Automatically find the folder where this script is running
folder_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(folder_path, 'iris.csv')

try:
    # Task 2: Data Cleaning & Preprocessing [cite: 38, 39]
    df = pd.read_csv(file_path)
    print("Step 1: Dataset loaded successfully!")

    # Check for missing values [cite: 41]
    print("\n--- Task 2: Data Cleaning ---")
    print("Missing Values Check:")
    print(df.isnull().sum()) 

    # Convert species (categorical) to numerical [cite: 43, 44]
    le = LabelEncoder()
    df['species'] = le.fit_transform(df['species'])
    print("\nStep 2: Species column converted to numerical format.")

    # Task 3: Exploratory Data Analysis (EDA) [cite: 48, 49, 50]
    print("\n--- Task 3: EDA Results ---")
    
    # Summary Statistics [cite: 52]
    print("Summary Statistics:")
    print(df.describe())

    # Data Visualization [cite: 53]
    print("\nStep 3: Generating Pairplot... Look for a new window!")
    sns.pairplot(df, hue='species')
    plt.show()

except Exception as e:
    print(f"Error: {e}")
    print("\nTip: Check kara ki 'iris.csv' ani 'Level1.py' ekach folder madhe aahet ka.")