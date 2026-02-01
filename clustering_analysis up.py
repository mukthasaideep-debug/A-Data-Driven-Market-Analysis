import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import MeanShift
import hdbscan
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
import collections
import warnings

# Suppress specific warning types
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ========== Function: Load and Prepare Data ==========
def load_and_prepare_data(csv_path="df_VEH0120_UK.csv"):
    df = pd.read_csv(csv_path)
    df = df[df['LicenceStatus'] == 'Licensed'].copy()

    label_encoders = {}
    for col in ['Make', 'GenModel', 'Fuel']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    part1_cols = ['2019Q1', '2019Q2', '2019Q3', '2019Q4', '2020Q1', '2020Q2', '2020Q3', '2020Q4', '2021Q1', '2021Q2']
    part2_cols = ['2021Q3', '2021Q4', '2022Q1', '2022Q2', '2022Q3', '2022Q4', '2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2']

    df['TotalPart1'] = df[part1_cols].sum(axis=1)
    df['TotalPart2'] = df[part2_cols].sum(axis=1)

    return df, label_encoders

# ========== Function: Evaluate Clustering ==========
def evaluate_clustering(X, labels, algo_name, combo_label, part_label):
    print(f"\n Evaluation for {algo_name} - {combo_label} - {part_label}:")

    # Number of clusters
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f" Number of clusters: {n_clusters}")

    # Cluster sizes
    cluster_counts = dict(collections.Counter(labels))
    print(f" Cluster sizes: {cluster_counts}")

    # Silhouette score
    if len(set(labels)) > 1 and -1 not in set(labels):
        score = silhouette_score(X, labels)
        print(f" Silhouette Score: {score:.3f}")
    else:
        print(" Silhouette Score: Not applicable (only 1 cluster or contains noise)")

    # Noise ratio for HDBSCAN
    if algo_name.upper() == "HDBSCAN":
        noise_ratio = np.sum(labels == -1) / len(labels)
        print(f" Noise ratio: {noise_ratio:.2%}")

# ========== Function: Run Clustering and Plot ==========
def run_clustering_umap(df_sub, combo_label, total_col, algo, algo_name, part_label):
    X = df_sub[['Make', 'GenModel']]
    X = X[df_sub[total_col] > 0]

    if X.shape[0] < 5:
        print(f"Skipping {combo_label} with {algo_name} - {part_label}: Not enough data ({X.shape[0]} rows)")
        return

    labels = algo.fit_predict(X)

    #  Evaluate clustering
    evaluate_clustering(X, labels, algo_name, combo_label, part_label)

    #  UMAP for visualization
    reducer = umap.UMAP(random_state=42)
    embedding = reducer.fit_transform(X)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=embedding[:, 0], y=embedding[:, 1], hue=labels, palette='viridis', s=60)
    plt.title(f"{algo_name} Clusters - {combo_label} - {part_label}")
    plt.xlabel("UMAP Dim 1")
    plt.ylabel("UMAP Dim 2")
    plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ========== Function: Run Best 4 Clustering Cases ==========
def run_best_four_plots(df, col1, col2, label_encoders):
    assert col1 != col2, "Choose two different columns"

    all_combos = df[[col1, col2]].drop_duplicates().values.tolist()
    part_configs = [
        ('TotalPart1', 'Part 1 (2019–Jun 2021)', hdbscan.HDBSCAN(min_cluster_size=5), 'HDBSCAN'),
        ('TotalPart1', 'Part 1 (2019–Jun 2021)', MeanShift(), 'Mean Shift'),
        ('TotalPart2', 'Part 2 (Jul 2021–2024)', hdbscan.HDBSCAN(min_cluster_size=5), 'HDBSCAN'),
        ('TotalPart2', 'Part 2 (Jul 2021–2024)', MeanShift(), 'Mean Shift'),
    ]

    for total_col, part_label, algo, algo_name in part_configs:
        best_subset = None
        best_label = ""
        best_size = 0

        for val1, val2 in all_combos:
            subset = df[(df[col1] == val1) & (df[col2] == val2)].copy()
            valid_data = subset[subset[total_col] > 0]
            if valid_data.shape[0] >= 5 and valid_data.shape[0] > best_size:
                best_subset = subset
                label1 = label_encoders[col1].inverse_transform([val1])[0]
                label2 = label_encoders[col2].inverse_transform([val2])[0]
                best_label = f"{col1}: {label1} | {col2}: {label2}"
                best_size = valid_data.shape[0]

        if best_subset is not None:
            print(f"\n Best group for {algo_name} - {part_label}: {best_label}")
            print(f"Using {best_size} rows for {algo_name} - {part_label} - {best_label}")
            run_clustering_umap(best_subset, best_label, total_col, algo, algo_name, part_label)
        else:
            print(f"\n No valid data for {algo_name} - {part_label}")

# ========== Run ==========
if __name__ == "__main__":
    df, encoders = load_and_prepare_data("df_VEH0120_UK.csv")

    # You can switch Fuel/Make/GenModel here
    run_best_four_plots(df, 'Fuel', 'Make', encoders)
    run_best_four_plots(df, 'Make', 'GenModel', encoders)
    run_best_four_plots(df, 'Fuel', 'GenModel', encoders)
