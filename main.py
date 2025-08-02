"""""
# 🎵 Spotify Song Data Analysis & Popularity Prediction

This project explores Spotify song data to uncover trends and predict song popularity based on audio
features like danceability, energy, and tempo.

## 📌 Project Objectives

- Clean and preprocess the Spotify dataset
- Visualize trends and relationships between audio features
- Build a regression model to predict a song's popularity
- Evaluate the model using Root Mean Squared Error (RMSE)

"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv('spotify_data.csv')
print("Initial shape:", df.shape)

# Preview data
print(df.head())
print(df.info())

# Drop unnecessary columns
df = df.drop(columns=['id', 'track_name', 'artist_name', 'album_name'], errors='ignore')

# Handle missing values
df = df.dropna()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Between Song Features")
plt.tight_layout()
plt.show()

# Visualization: Popularity Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['popularity'], bins=30, kde=True, color='green')
plt.title('Distribution of Song Popularity')
plt.xlabel('Popularity')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Scatterplot: Danceability vs Energy
plt.figure(figsize=(8, 5))
sns.scatterplot(x='danceability', y='energy', hue='popularity', size='popularity', data=df, palette='viridis')
plt.title('Danceability vs Energy')
plt.tight_layout()
plt.show()

# Select features for regression, target modeling
features = ['danceability', 'energy', 'acousticness', 'valence', 'liveness', 'speechiness', 'tempo', 'duration_ms']
X = df[features]
y = df['popularity']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=20)

# Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

# Make an Evaluation
rmse = np.sqrt(mean_squared_error(y_test, predictions))
print(f"RMSE on Test Set: {rmse:.2f}")

# Show actual vs predicted
results = pd.DataFrame({'Actual': y_test, 'Predicted': predictions})
print(results.head(10))



