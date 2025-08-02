# 🎵 Spotify Song Data Analysis & Popularity Prediction

This project explores Spotify song data to uncover trends and predict song popularity based on audio features like danceability, energy, and tempo.

## 📌 Project Objectives

- Clean and preprocess the Spotify dataset
- Visualize trends and relationships between audio features
- Build a regression model to predict a song's popularity
- Evaluate the model using Root Mean Squared Error (RMSE)

---

## 📁 Dataset

Used a public dataset from Kaggle containing metadata and audio features for thousands of songs, including:

- `danceability`, `energy`, `acousticness`, `valence`, `tempo`, `speechiness`, etc.
- `popularity` (target variable)
- `duration_ms`

> If you'd like to use the same dataset, check out:
> [Spotify Dataset 114K Songs](https://www.kaggle.com/datasets/priyamchoksi/spotify-dataset-114k-songs)

---

## 🧪 Tools & Libraries

- **Python**
- **Pandas** – data manipulation
- **Matplotlib & Seaborn** – data visualization
- **Scikit-learn** – machine learning (regression, evaluation)

---

## 📊 Key Visualizations

- Distribution of song popularity
- Correlation heatmap of audio features
- Scatter plots (e.g., Danceability vs Energy)
- Actual vs Predicted popularity

---

## ⚙️ Machine Learning

A **Linear Regression** model was trained to predict song popularity based on the following features:

```python
['danceability', 'energy', 'acousticness', 'valence', 
 'liveness', 'speechiness', 'tempo', 'duration_ms']



Created by Rohit Vasu

Feel free to contact me via email at rohitvasu91@gmail.com or on GitHub.

Enjoy!
