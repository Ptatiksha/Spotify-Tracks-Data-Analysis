import os
import warnings
import time
import subprocess

warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# SPOTIFY TRACKS DATA ANALYSIS & GENRE PREDICTION
# ============================================================

DATA_FILE = "dataset.csv"
PLOTS_DIR = "plots"

os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 70)
print("        SPOTIFY TRACKS DATA ANALYSIS & GENRE PREDICTION")
print("=" * 70)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\n1. DATASET INFORMATION")
print("-" * 50)

if not os.path.exists(DATA_FILE):

    print("ERROR: dataset.csv not found!")

    print(
        "Please keep dataset.csv in the same folder as "
        "spotify_project.py"
    )

    input("\nPress Enter to close...")
    exit()


df = pd.read_csv(DATA_FILE)


print("Rows    :", df.shape[0])
print("Columns :", df.shape[1])


print("\nColumns:")
print(list(df.columns))


# ============================================================
# 2. DATA PREPROCESSING
# ============================================================

print("\n2. DATA PREPROCESSING")
print("-" * 50)


before = len(df)

df = df.drop_duplicates()

after = len(df)


print(
    "Duplicate rows removed:",
    before - after
)


# ============================================================
# EXPLICIT CONVERSION
# ============================================================

if "explicit" in df.columns:

    df["explicit"] = (

        df["explicit"]
        .astype(str)
        .str.lower()
        .map({

            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0

        })

    )


# ============================================================
# DURATION CONVERSION
# ============================================================

if "duration_ms" in df.columns:

    df["duration_min"] = (
        df["duration_ms"] / 60000
    )


# ============================================================
# 3. SELECT FEATURES
# ============================================================

features = [

    "popularity",
    "duration_ms",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature"

]


available_features = []


for column in features:

    if column in df.columns:

        available_features.append(
            column
        )


print(
    "\nFeatures used for analysis:"
)

print(
    available_features
)


# ============================================================
# 4. MISSING VALUES
# ============================================================

print(
    "\nMissing Values:"
)

print(
    "-" * 50
)


check_columns = (
    available_features
    + ["track_genre"]
)


print(
    df[check_columns]
    .isnull()
    .sum()
)


df = df.dropna(
    subset=check_columns
)


print(
    "\nCleaned Dataset Shape:"
)

print(
    df.shape
)


# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================

print(
    "\n3. DESCRIPTIVE STATISTICS"
)

print(
    "-" * 50
)


print(

    df[available_features]
    .describe()
    .round(2)

)


# ============================================================
# 6. TOP GENRES
# ============================================================

print(
    "\n4. TOP 15 GENRES"
)

print(
    "-" * 50
)


top_genres = (

    df["track_genre"]
    .value_counts()
    .head(15)

)


print(
    top_genres
)


# ============================================================
# 7. TOP ARTISTS
# ============================================================

print(
    "\n5. TOP 15 ARTISTS"
)

print(
    "-" * 50
)


if "artists" in df.columns:

    top_artists = (

        df["artists"]
        .value_counts()
        .head(15)

    )

    print(
        top_artists
    )


# ============================================================
# 8. VISUALIZATION
# ============================================================

print(
    "\n6. CREATING VISUALIZATIONS"
)

print(
    "-" * 50
)


sns.set_theme(
    style="whitegrid"
)


# ============================================================
# GRAPH OPEN FUNCTION
# ============================================================

def open_graph(filename):

    filepath = os.path.abspath(
        os.path.join(
            PLOTS_DIR,
            filename
        )
    )


    # Save graph

    plt.tight_layout()

    plt.savefig(
        filepath,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


    print(
        "\nGraph saved:"
    )

    print(
        filepath
    )


    # Open image using Windows

    os.startfile(
        filepath
    )


    # Small delay so graphs don't open
    # at exactly the same time

    time.sleep(2)


# ============================================================
# GRAPH 1
# ============================================================

print(
    "\nOpening Graph 1..."
)


plt.figure(
    figsize=(10, 6)
)


sns.histplot(

    df["popularity"],

    bins=30,

    kde=True

)


plt.title(
    "Spotify Track Popularity Distribution",
    fontsize=16
)


plt.xlabel(
    "Popularity"
)


plt.ylabel(
    "Number of Tracks"
)


open_graph(
    "01_popularity_distribution.png"
)


# ============================================================
# GRAPH 2
# ============================================================

print(
    "\nOpening Graph 2..."
)


plt.figure(
    figsize=(12, 7)
)


sns.barplot(

    x=top_genres.values,

    y=top_genres.index

)


plt.title(
    "Top 15 Genres by Number of Tracks",
    fontsize=16
)


plt.xlabel(
    "Number of Tracks"
)


plt.ylabel(
    "Genre"
)


open_graph(
    "02_top_genres.png"
)


# ============================================================
# GRAPH 3
# ============================================================

print(
    "\nOpening Graph 3..."
)


genre_popularity = (

    df.groupby(
        "track_genre"
    )["popularity"]

    .mean()

    .sort_values(
        ascending=False
    )

    .head(15)

)


plt.figure(
    figsize=(12, 7)
)


sns.barplot(

    x=genre_popularity.values,

    y=genre_popularity.index

)


plt.title(
    "Top 15 Genres by Average Popularity",
    fontsize=16
)


plt.xlabel(
    "Average Popularity"
)


plt.ylabel(
    "Genre"
)


open_graph(
    "03_genre_average_popularity.png"
)


# ============================================================
# SAMPLE DATA
# ============================================================

sample_size = min(
    10000,
    len(df)
)


sample_df = df.sample(

    n=sample_size,

    random_state=42

)


# ============================================================
# GRAPH 4
# ============================================================

print(
    "\nOpening Graph 4..."
)


plt.figure(
    figsize=(10, 7)
)


sns.scatterplot(

    data=sample_df,

    x="danceability",

    y="energy",

    alpha=0.4

)


plt.title(
    "Danceability vs Energy",
    fontsize=16
)


plt.xlabel(
    "Danceability"
)


plt.ylabel(
    "Energy"
)


open_graph(
    "04_danceability_vs_energy.png"
)


# ============================================================
# GRAPH 5
# ============================================================

print(
    "\nOpening Graph 5..."
)


plt.figure(
    figsize=(10, 7)
)


sns.scatterplot(

    data=sample_df,

    x="energy",

    y="popularity",

    alpha=0.4

)


plt.title(
    "Energy vs Popularity",
    fontsize=16
)


plt.xlabel(
    "Energy"
)


plt.ylabel(
    "Popularity"
)


open_graph(
    "05_energy_vs_popularity.png"
)


# ============================================================
# GRAPH 6 - CORRELATION MATRIX
# ============================================================

print(
    "\n7. CREATING CORRELATION MATRIX"
)

print(
    "-" * 50
)


correlation_columns = []


for column in available_features:

    if pd.api.types.is_numeric_dtype(
        df[column]
    ):

        correlation_columns.append(
            column
        )


correlation_matrix = (

    df[correlation_columns]
    .corr()

)


print(
    "\nOpening Graph 6..."
)


plt.figure(
    figsize=(13, 10)
)


sns.heatmap(

    correlation_matrix,

    annot=True,

    fmt=".2f",

    cmap="coolwarm",

    center=0

)


plt.title(
    "Correlation Matrix of Spotify Audio Features",
    fontsize=16
)


open_graph(
    "06_correlation_matrix.png"
)


# ============================================================
# GRAPH 7 - BOXPLOT
# ============================================================

print(
    "\nOpening Graph 7..."
)


box_columns = [

    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence"

]


box_columns = [

    column

    for column in box_columns

    if column in df.columns

]


plt.figure(
    figsize=(14, 7)
)


sns.boxplot(
    data=df[box_columns]
)


plt.title(
    "Distribution of Spotify Audio Features",
    fontsize=16
)


plt.xticks(
    rotation=35
)


open_graph(
    "07_audio_features_boxplot.png"
)


print(
    "\nAll 7 analysis graphs created."
)


# ============================================================
# 9. MACHINE LEARNING
# ============================================================

print(
    "\n8. MACHINE LEARNING - GENRE PREDICTION"
)

print(
    "-" * 50
)


selected_genres = (

    df["track_genre"]
    .value_counts()
    .head(10)
    .index

)


print(
    "\nSelected Genres:"
)


for genre in selected_genres:

    print(
        "-",
        genre
    )


# ============================================================
# CREATE ML DATASET
# ============================================================

ml_df = df[

    df["track_genre"]
    .isin(selected_genres)

].copy()


# ============================================================
# BALANCE DATASET
# ============================================================

balanced_parts = []


for genre in selected_genres:

    genre_data = ml_df[

        ml_df["track_genre"]
        == genre

    ]


    sample_count = min(

        len(genre_data),

        1000

    )


    genre_sample = genre_data.sample(

        n=sample_count,

        random_state=42

    )


    balanced_parts.append(
        genre_sample
    )


ml_df = pd.concat(

    balanced_parts,

    ignore_index=True

)


print(
    "\nMachine Learning Dataset Shape:"
)

print(
    ml_df.shape
)


# ============================================================
# 10. X AND Y
# ============================================================

X = ml_df[
    available_features
].copy()


y = ml_df[
    "track_genre"
].copy()


X = X.replace(

    [np.inf, -np.inf],

    np.nan

)


valid_rows = (

    X.notnull()
    .all(axis=1)

)


X = X.loc[
    valid_rows
]


y = y.loc[
    valid_rows
]


print(
    "\nX Shape:",
    X.shape
)


print(
    "Y Shape:",
    y.shape
)


# ============================================================
# 11. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)


print(
    "\nTraining Samples:",
    len(X_train)
)


print(
    "Testing Samples :",
    len(X_test)
)


# ============================================================
# 12. MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression":

        Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "model",

                LogisticRegression(

                    max_iter=1000

                )

            )

        ]),


    "Decision Tree":

        DecisionTreeClassifier(

            random_state=42,

            max_depth=20

        ),


    "Random Forest":

        RandomForestClassifier(

            n_estimators=100,

            random_state=42,

            n_jobs=-1

        )

}


# ============================================================
# 13. TRAIN MODELS
# ============================================================

results = []


print(
    "\nMODEL ACCURACY"
)

print(
    "-" * 50
)


for name, model in models.items():

    print(
        "\nTraining:",
        name
    )


    model.fit(

        X_train,

        y_train

    )


    predictions = model.predict(

        X_test

    )


    accuracy = accuracy_score(

        y_test,

        predictions

    )


    results.append(

        (
            name,

            accuracy

        )

    )


    print(

        "Accuracy:",

        round(

            accuracy * 100,

            2

        ),

        "%"

    )


# ============================================================
# 14. FINAL MODEL ACCURACY
# ============================================================

result_df = pd.DataFrame(

    results,

    columns=[

        "Model",

        "Accuracy"

    ]

)


result_df[
    "Accuracy_Percent"
] = (

    result_df["Accuracy"] * 100

)


print(
    "\n9. FINAL MODEL ACCURACY"
)

print(
    "-" * 50
)


print(

    result_df[

        [

            "Model",

            "Accuracy_Percent"

        ]

    ]

    .round(2)

    .to_string(
        index=False
    )

)


# ============================================================
# GRAPH 8
# ============================================================

print(
    "\nOpening Graph 8..."
)


plt.figure(
    figsize=(10, 6)
)


sns.barplot(

    data=result_df,

    x="Model",

    y="Accuracy_Percent"

)


plt.title(
    "Machine Learning Model Accuracy Comparison",
    fontsize=16
)


plt.xlabel(
    "Machine Learning Model"
)


plt.ylabel(
    "Accuracy (%)"
)


plt.ylim(
    0,
    100
)


plt.xticks(
    rotation=15
)


open_graph(
    "08_model_accuracy_comparison.png"
)


# ============================================================
# 15. BEST MODEL
# ============================================================

best_index = (

    result_df[
        "Accuracy"
    ]

    .idxmax()

)


best_model = (

    result_df.loc[

        best_index,

        "Model"

    ]

)


best_accuracy = (

    result_df.loc[

        best_index,

        "Accuracy_Percent"

    ]

)


print(
    "\n10. BEST MODEL"
)

print(
    "-" * 50
)


print(
    "Best Model:",
    best_model
)


print(
    "Best Accuracy:",
    round(
        best_accuracy,
        2
    ),
    "%"
)


# ============================================================
# PROJECT COMPLETED
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "PROJECT COMPLETED SUCCESSFULLY!"
)

print(
    "=" * 70
)


print(
    "\nAll graphs are saved inside:"
)


print(
    os.path.abspath(
        PLOTS_DIR
    )
)


print(
    "\nTotal visualizations created: 8"
)


print(
    "\nSpotify analysis and genre prediction completed."
)


input(
    "\nPress Enter to close..."
)