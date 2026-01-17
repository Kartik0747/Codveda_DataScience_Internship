import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# 1. Upload a file
folder_path = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(folder_path, ' sentiment.csv')

try:
    df = pd.read_csv(file_path)
    print("Dataset loaded succesfully!")

    # 2. Data cleaning
    # To remove extra spaces from sentiment columns
    df['Sentiment'] = df['Sentiment'].str.strip()
    
    #To convert text into numbers
    le = LabelEncoder()
    df['Sentiment_Num'] = le.fit_transform(df['Sentiment'])

    # Using 'Retweets' and 'Likes' for modeling  (Missing values will filled by 0)
    X = df[['Retweets', 'Likes']].fillna(0)
    y = df['Sentiment_Num']

    # --- TASK 2: CLASSIFICATION ---
    # Making two parts of Dataset: 80% For training, 20% for testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Making logistic regression model
    model = LogisticRegression()
    model.fit(X_train, y_train) # Guiding a model

    # Checking accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTask 2 (Classification) Accuracy: {accuracy * 100:.2f}%")

    # --- TASK 3: CLUSTERING ---
    # Telling computer to make 3 groups from Likes/Retweets
    kmeans = KMeans(n_clusters=3, random_state=42)
    df['Cluster'] = kmeans.fit_predict(X)

    # Visualization: Making group
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Retweets', y='Likes', hue='Cluster', palette='bright')
    plt.title("Sentiment Clustering (Likes vs Retweets)")
    print("\nTask 3:The graph of Cluster is coming on screen")
    plt.show()

    print("\nChecking that the tasks of Level 2 are completed!")

except Exception as e:
    print(f"Error occured: {e}")