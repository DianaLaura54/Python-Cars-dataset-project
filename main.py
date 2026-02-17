

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
import warnings
warnings.filterwarnings('ignore')


print("=" * 60)
print("LOADING AND EXPLORING THE CARS DATASET")
print("=" * 60)

df = pd.read_csv('cars.csv')

print("\n--- Dataset Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Dataset Info ---")
print(df.info())


print("\n" + "=" * 60)
print("MISSING VALUES TREATMENT")
print("=" * 60)

print("\n--- Missing Values Count ---")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found!")

print("\n--- Missing Values Percentage ---")
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage[missing_percentage > 0] if missing_percentage.sum() > 0 else "No missing values!")


categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

print(f"\n--- Categorical Columns ({len(categorical_cols)}) ---")
print(categorical_cols)

print(f"\n--- Numerical Columns ({len(numerical_cols)}) ---")
print(numerical_cols)


for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"Filled missing values in '{col}' with median: {median_val}")


for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"Filled missing values in '{col}' with mode: {mode_val}")

print("\n--- After Treatment: Missing Values ---")
print(f"Total missing values: {df.isnull().sum().sum()}")


print("\n" + "=" * 60)
print("DATA PREPARATION FOR CLUSTERING")
print("=" * 60)



cat_features = ['Type', 'Origin', 'DriveTrain']
num_features = ['MSRP', 'EngineSize', 'Cylinders', 'Horsepower', 'MPG_City', 'MPG_Highway', 'Weight']

#
df_cluster = df[cat_features + num_features].copy()

print(f"\n--- Selected Features for Clustering ---")
print(f"Categorical: {cat_features}")
print(f"Numerical: {num_features}")


print("\n" + "=" * 60)
print("K-MODES CLUSTERING (CATEGORICAL DATA)")
print("=" * 60)


df_categorical = df[cat_features].copy()


label_encoders = {}
df_cat_encoded = df_categorical.copy()
for col in cat_features:
    le = LabelEncoder()
    df_cat_encoded[col] = le.fit_transform(df_categorical[col])
    label_encoders[col] = le


print("\n--- Finding Optimal K for K-Modes ---")
cost_values = []
silhouette_scores_kmodes = []
K_range = range(2, 10)

for k in K_range:
    km = KModes(n_clusters=k, init='Huang', n_init=5, random_state=42, verbose=0)
    km.fit(df_categorical)
    cost_values.append(km.cost_)
    

    if k > 1:
        sil_score = silhouette_score(df_cat_encoded, km.labels_)
        silhouette_scores_kmodes.append(sil_score)
        print(f"K={k}: Cost={km.cost_:.2f}, Silhouette Score={sil_score:.4f}")


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(K_range, cost_values, 'bx-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[0].set_ylabel('Cost', fontsize=12)
axes[0].set_title('K-Modes: Elbow Method', fontsize=14)
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores_kmodes, 'rx-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('K-Modes: Silhouette Scores', fontsize=14)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kmodes_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()


optimal_k_kmodes = K_range[np.argmax(silhouette_scores_kmodes)]
print(f"\n--- Optimal K for K-Modes: {optimal_k_kmodes} (based on Silhouette Score) ---")


km_final = KModes(n_clusters=optimal_k_kmodes, init='Huang', n_init=10, random_state=42, verbose=0)
kmodes_clusters = km_final.fit_predict(df_categorical)
df['KModes_Cluster'] = kmodes_clusters

print(f"\n--- K-Modes Cluster Distribution ---")
print(df['KModes_Cluster'].value_counts().sort_index())


final_sil_kmodes = silhouette_score(df_cat_encoded, kmodes_clusters)
print(f"\n--- K-Modes Final Silhouette Score: {final_sil_kmodes:.4f} ---")


print("\n" + "=" * 60)
print("K-PROTOTYPES CLUSTERING (MIXED DATA)")
print("=" * 60)


scaler = StandardScaler()
df_num_scaled = scaler.fit_transform(df[num_features])


df_kproto = np.column_stack([df_num_scaled, df[cat_features].values])


categorical_indices = list(range(len(num_features), len(num_features) + len(cat_features)))


print("\n--- Finding Optimal K for K-Prototypes ---")
cost_values_kproto = []
silhouette_scores_kproto = []


df_all_encoded = np.column_stack([df_num_scaled, df_cat_encoded.values])

for k in K_range:
    kproto = KPrototypes(n_clusters=k, init='Huang', n_init=5, random_state=42, verbose=0)
    kproto.fit(df_kproto, categorical=categorical_indices)
    cost_values_kproto.append(kproto.cost_)
    
    if k > 1:
        sil_score = silhouette_score(df_all_encoded, kproto.labels_)
        silhouette_scores_kproto.append(sil_score)
        print(f"K={k}: Cost={kproto.cost_:.2f}, Silhouette Score={sil_score:.4f}")


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(K_range, cost_values_kproto, 'bx-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[0].set_ylabel('Cost', fontsize=12)
axes[0].set_title('K-Prototypes: Elbow Method', fontsize=14)
axes[0].grid(True, alpha=0.3)

axes[1].plot(K_range, silhouette_scores_kproto, 'rx-', linewidth=2, markersize=8)
axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('K-Prototypes: Silhouette Scores', fontsize=14)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kprototypes_evaluation.png', dpi=150, bbox_inches='tight')
plt.show()


optimal_k_kproto = K_range[np.argmax(silhouette_scores_kproto)]
print(f"\n--- Optimal K for K-Prototypes: {optimal_k_kproto} (based on Silhouette Score) ---")

#
kproto_final = KPrototypes(n_clusters=optimal_k_kproto, init='Huang', n_init=10, random_state=42, verbose=0)
kproto_clusters = kproto_final.fit_predict(df_kproto, categorical=categorical_indices)
df['KPrototypes_Cluster'] = kproto_clusters

print(f"\n--- K-Prototypes Cluster Distribution ---")
print(df['KPrototypes_Cluster'].value_counts().sort_index())


final_sil_kproto = silhouette_score(df_all_encoded, kproto_clusters)
print(f"\n--- K-Prototypes Final Silhouette Score: {final_sil_kproto:.4f} ---")


print("\n" + "=" * 60)
print("CLUSTERING PERFORMANCE COMPARISON")
print("=" * 60)

comparison_df = pd.DataFrame({
    'Algorithm': ['K-Modes', 'K-Prototypes'],
    'Optimal K': [optimal_k_kmodes, optimal_k_kproto],
    'Silhouette Score': [final_sil_kmodes, final_sil_kproto],
    'Data Type': ['Categorical Only', 'Mixed (Numerical + Categorical)']
})
print("\n")
print(comparison_df.to_string(index=False))


print("\n" + "=" * 60)
print("GRAPHICAL REPRESENTATIONS - CLUSTER VISUALIZATIONS")
print("=" * 60)


colors_kmodes = plt.cm.Set2(np.linspace(0, 1, optimal_k_kmodes))
colors_kproto = plt.cm.Set1(np.linspace(0, 1, optimal_k_kproto))


print("\n--- K-Modes Cluster Visualizations ---")


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, col in enumerate(cat_features):
    crosstab = pd.crosstab(df[col], df['KModes_Cluster'])
    crosstab.plot(kind='bar', ax=axes[idx], colormap='Set2', edgecolor='black')
    axes[idx].set_title(f'{col} Distribution by K-Modes Cluster', fontsize=12)
    axes[idx].set_xlabel(col, fontsize=10)
    axes[idx].set_ylabel('Count', fontsize=10)
    axes[idx].legend(title='Cluster')
    axes[idx].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('kmodes_categorical_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

fig, ax = plt.subplots(figsize=(12, 8))
cluster_profile = df.groupby('KModes_Cluster')[cat_features].apply(
    lambda x: x.apply(lambda y: y.value_counts().idxmax())
)
print("\n--- K-Modes Cluster Profiles (Most Common Category) ---")
print(cluster_profile)


print("\n--- K-Prototypes Cluster Visualizations ---")


fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()


plot_pairs = [
    ('MSRP', 'Horsepower'),
    ('EngineSize', 'Horsepower'),
    ('MPG_City', 'MPG_Highway'),
    ('Weight', 'Horsepower'),
    ('MSRP', 'MPG_City'),
    ('EngineSize', 'Weight')
]

for idx, (x_col, y_col) in enumerate(plot_pairs):
    scatter = axes[idx].scatter(df[x_col], df[y_col], c=df['KPrototypes_Cluster'], 
                                 cmap='Set1', alpha=0.7, edgecolors='black', linewidth=0.5, s=50)
    axes[idx].set_xlabel(x_col, fontsize=11)
    axes[idx].set_ylabel(y_col, fontsize=11)
    axes[idx].set_title(f'{x_col} vs {y_col}\n(K-Prototypes Clusters)', fontsize=12)
    axes[idx].grid(True, alpha=0.3)

plt.colorbar(scatter, ax=axes, label='Cluster', shrink=0.5)
plt.tight_layout()
plt.savefig('kprototypes_scatter_plots.png', dpi=150, bbox_inches='tight')
plt.show()


fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, col in enumerate(num_features):
    if idx < len(axes):
        df.boxplot(column=col, by='KPrototypes_Cluster', ax=axes[idx])
        axes[idx].set_title(f'{col} by Cluster', fontsize=12)
        axes[idx].set_xlabel('Cluster', fontsize=10)
        axes[idx].set_ylabel(col, fontsize=10)


if len(num_features) < len(axes):
    for i in range(len(num_features), len(axes)):
        fig.delaxes(axes[i])

plt.suptitle('Numerical Features Distribution by K-Prototypes Cluster', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('kprototypes_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, col in enumerate(cat_features):
    crosstab = pd.crosstab(df[col], df['KPrototypes_Cluster'])
    crosstab.plot(kind='bar', ax=axes[idx], colormap='Set1', edgecolor='black')
    axes[idx].set_title(f'{col} Distribution by K-Prototypes Cluster', fontsize=12)
    axes[idx].set_xlabel(col, fontsize=10)
    axes[idx].set_ylabel('Count', fontsize=10)
    axes[idx].legend(title='Cluster')
    axes[idx].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('kprototypes_categorical_distribution.png', dpi=150, bbox_inches='tight')
plt.show()


print("\n--- K-Prototypes Cluster Summary (Numerical Features) ---")
cluster_summary = df.groupby('KPrototypes_Cluster')[num_features].mean().round(2)
print(cluster_summary)

print("\n--- K-Prototypes Cluster Profiles (Categorical - Most Common) ---")
kproto_cat_profile = df.groupby('KPrototypes_Cluster')[cat_features].apply(
    lambda x: x.apply(lambda y: y.value_counts().idxmax())
)
print(kproto_cat_profile)


print("\n--- Creating Pairplot for Key Features ---")
selected_features = ['MSRP', 'Horsepower', 'MPG_City', 'Weight', 'KPrototypes_Cluster']
df_pairplot = df[selected_features].copy()
df_pairplot['KPrototypes_Cluster'] = df_pairplot['KPrototypes_Cluster'].astype(str)

sns.pairplot(df_pairplot, hue='KPrototypes_Cluster', palette='Set1', 
             diag_kind='kde', plot_kws={'alpha': 0.7, 'edgecolor': 'black', 'linewidth': 0.5})
plt.suptitle('Pairplot of Key Features by K-Prototypes Cluster', y=1.02, fontsize=14)
plt.savefig('kprototypes_pairplot.png', dpi=150, bbox_inches='tight')
plt.show()


print("\n--- Correlation Analysis within Clusters ---")
fig, axes = plt.subplots(1, optimal_k_kproto, figsize=(6*optimal_k_kproto, 5))
if optimal_k_kproto == 1:
    axes = [axes]

for cluster in range(optimal_k_kproto):
    cluster_data = df[df['KPrototypes_Cluster'] == cluster][num_features]
    corr_matrix = cluster_data.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[cluster],
                fmt='.2f', square=True, linewidths=0.5)
    axes[cluster].set_title(f'Correlation Matrix - Cluster {cluster}', fontsize=12)

plt.tight_layout()
plt.savefig('cluster_correlations.png', dpi=150, bbox_inches='tight')
plt.show()


print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("\n--- Clustering Results Summary ---")
print(f"""
1. K-MODES CLUSTERING (Categorical Data Only):
   - Features Used: {cat_features}
   - Optimal Number of Clusters: {optimal_k_kmodes}
   - Silhouette Score: {final_sil_kmodes:.4f}
   
2. K-PROTOTYPES CLUSTERING (Mixed Data):
   - Categorical Features: {cat_features}
   - Numerical Features: {num_features}
   - Optimal Number of Clusters: {optimal_k_kproto}
   - Silhouette Score: {final_sil_kproto:.4f}

3. MISSING VALUES TREATMENT:
   - Numerical columns: Filled with median
   - Categorical columns: Filled with mode
   
4. VISUALIZATIONS SAVED:
   - kmodes_evaluation.png: Elbow and Silhouette plots for K-Modes
   - kprototypes_evaluation.png: Elbow and Silhouette plots for K-Prototypes
   - kmodes_categorical_distribution.png: Categorical distribution by K-Modes clusters
   - kprototypes_scatter_plots.png: Scatter plots colored by K-Prototypes clusters
   - kprototypes_boxplots.png: Boxplots of numerical features by cluster
   - kprototypes_categorical_distribution.png: Categorical distribution by K-Prototypes clusters
   - kprototypes_pairplot.png: Pairplot of key features by cluster
   - cluster_correlations.png: Correlation matrices within each cluster
""")


df.to_csv('cars_clustered.csv', index=False)
print("\n--- Clustered data saved to 'cars_clustered.csv' ---")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE!")
print("=" * 60)