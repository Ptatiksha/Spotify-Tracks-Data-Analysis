# Spotify Tracks Data Analysis & Genre Prediction

## Project Overview

This project performs data analysis and genre prediction using a Spotify
Tracks dataset containing 114,000 tracks.

The project uses Python for data preprocessing, statistical analysis,
data visualization, and machine learning.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Machine Learning

## Dataset

The dataset contains 114,000 Spotify tracks with 21 columns including:

- Track information
- Artist information
- Popularity
- Danceability
- Energy
- Loudness
- Acousticness
- Instrumentalness
- Valence
- Tempo
- Track Genre

## Data Preprocessing

The project performs:

- Duplicate removal
- Missing value checking
- Data cleaning
- Feature selection
- Dataset preparation

## Data Analysis

The project analyzes:

- Track popularity
- Top genres
- Top artists
- Genre popularity
- Audio features
- Feature correlations

## Visualizations

The project generates 8 visualizations:

1. Spotify Track Popularity Distribution
2. Top 15 Genres
3. Top 15 Genres by Average Popularity
4. Danceability vs Energy
5. Energy vs Popularity
6. Correlation Matrix
7. Audio Features Boxplot
8. Machine Learning Model Accuracy Comparison

## Machine Learning

Three machine learning algorithms were used:

1. Logistic Regression
2. Decision Tree
3. Random Forest

The models were trained to predict the music genre using Spotify audio
features.

## Model Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 45.4% |
| Decision Tree | 56.1% |
| Random Forest | 64.1% |

### Best Model

**Random Forest**

Accuracy: **64.1%**

## Project Structure

```text
Spotify-Tracks-Data-Analysis/
│
├── spotify_project.py
├── dataset.csv
├── README.md
│
└── plots/
    ├── 01_popularity_distribution.png
    ├── 02_top_genres.png
    ├── 03_genre_average_popularity.png
    ├── 04_danceability_vs_energy.png
    ├── 05_energy_vs_popularity.png
    ├── 06_correlation_matrix.png
    ├── 07_audio_features_boxplot.png
    └── 08_model_accuracy_comparison.png
