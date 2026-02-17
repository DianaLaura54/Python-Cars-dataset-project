# Cars Dataset Clustering Analysis

## Project Overview

This project performs comprehensive clustering analysis on the Python Cars dataset using techniques appropriate for both **numerical** and **categorical** attributes. The analysis employs **K-Modes** and **K-Prototypes** clustering algorithms, evaluates performance using the **Silhouette Score**, and provides graphical representations to mine dependencies between attributes.

---

## Table of Contents

1. [Requirements Fulfilled](#requirements-fulfilled)
2. [Dataset Description](#dataset-description)
3. [Missing Values Treatment](#missing-values-treatment)
4. [Clustering Techniques](#clustering-techniques)
   - [K-Modes Clustering](#k-modes-clustering)
   - [K-Prototypes Clustering](#k-prototypes-clustering)
5. [Performance Evaluation](#performance-evaluation)
6. [Graphical Representations](#graphical-representations)
7. [Results Summary](#results-summary)
8. [How to Run](#how-to-run)
9. [Dependencies](#dependencies)
10. [References](#references)

---

## Requirements Fulfilled

| Requirement | Implementation | Status |
|-------------|----------------|--------|
| Clustering for numerical & categorical attributes | K-Modes (categorical) + K-Prototypes (mixed) | ✅ |
| K-Modes clustering | Implemented with Huang initialization | ✅ |
| K-Prototype clustering | Implemented for mixed data types | ✅ |
| Silhouette score assessment | Evaluated for K=2 to K=9 for both algorithms | ✅ |
| Graphical representations with cluster colors | 8 different visualization types | ✅ |
| Missing values treatment | Median (numerical) / Mode (categorical) | ✅ |

---

## Dataset Description

The **Cars dataset** contains 428 records with 15 attributes describing various car characteristics:

### Categorical Attributes (5)
| Attribute | Description | Example Values |
|-----------|-------------|----------------|
| `Make` | Car manufacturer | Acura, BMW, Toyota |
| `Model` | Car model name | MDX, Camry, Civic |
| `Type` | Vehicle type | Sedan, SUV, Sports, Wagon, Truck, Hybrid |
| `Origin` | Manufacturing region | Asia, Europe, USA |
| `DriveTrain` | Drive configuration | Front, Rear, All |

### Numerical Attributes (10)
| Attribute | Description | Unit |
|-----------|-------------|------|
| `MSRP` | Manufacturer's Suggested Retail Price | USD |
| `Invoice` | Dealer invoice price | USD |
| `EngineSize` | Engine displacement | Liters |
| `Cylinders` | Number of cylinders | Count |
| `Horsepower` | Engine power | HP |
| `MPG_City` | Fuel efficiency (city) | Miles/Gallon |
| `MPG_Highway` | Fuel efficiency (highway) | Miles/Gallon |
| `Weight` | Vehicle weight | Pounds |
| `Wheelbase` | Distance between axles | Inches |
| `Length` | Overall vehicle length | Inches |

---

## Missing Values Treatment

### Detection
```
Missing Values Count:
- Cylinders: 2 values (0.47% of data)
```

### Strategy
We employed a robust imputation strategy based on data type:

| Data Type | Strategy | Rationale |
|-----------|----------|-----------|
| **Numerical** | Median imputation | Robust to outliers, preserves central tendency |
| **Categorical** | Mode imputation | Uses most frequent category, maintains distribution |

### Implementation
```python
# Numerical columns: fill with median
for col in numerical_cols:
    if df[col].isnull().sum() > 0:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

# Categorical columns: fill with mode
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
```

### Result
- **Cylinders** column: 2 missing values filled with median value **6.0**
- **Total missing values after treatment: 0**

---

## Clustering Techniques

### K-Modes Clustering

**K-Modes** is specifically designed for clustering **categorical data**. Unlike K-Means which uses Euclidean distance, K-Modes uses:

- **Dissimilarity measure**: Simple matching (counts mismatches between categorical values)
- **Mode**: Instead of mean, uses the most frequent category in each cluster

#### Features Used
```python
cat_features = ['Type', 'Origin', 'DriveTrain']
```

#### Algorithm Configuration
```python
KModes(
    n_clusters=k,
    init='Huang',      # Huang initialization method
    n_init=10,         # Number of initializations
    random_state=42    # Reproducibility
)
```

#### Why K-Modes?
- Traditional K-Means cannot handle categorical variables
- Euclidean distance is meaningless for categories
- K-Modes uses frequency-based dissimilarity measures

---

### K-Prototypes Clustering

**K-Prototypes** extends K-Modes to handle **mixed data** (both numerical and categorical). It combines:

- **K-Means** component for numerical attributes (Euclidean distance)
- **K-Modes** component for categorical attributes (matching dissimilarity)

#### Features Used
```python
# Categorical features
cat_features = ['Type', 'Origin', 'DriveTrain']

# Numerical features (standardized)
num_features = ['MSRP', 'EngineSize', 'Cylinders', 'Horsepower', 
                'MPG_City', 'MPG_Highway', 'Weight']
```

#### Data Preprocessing
```python
# Standardize numerical features (important for distance calculations)
scaler = StandardScaler()
df_num_scaled = scaler.fit_transform(df[num_features])

# Combine scaled numerical with categorical data
df_kproto = np.column_stack([df_num_scaled, df[cat_features].values])
```

#### Algorithm Configuration
```python
KPrototypes(
    n_clusters=k,
    init='Huang',
    n_init=10,
    random_state=42
)
```

#### Why K-Prototypes?
- Handles real-world datasets with mixed attribute types
- Preserves the nature of each attribute type
- More comprehensive clustering than using only one data type

---

## Performance Evaluation

### Silhouette Score

The **Silhouette Score** measures how similar an object is to its own cluster compared to other clusters:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$

Where:
- $a(i)$ = mean distance to other points in same cluster
- $b(i)$ = mean distance to points in nearest different cluster

#### Interpretation
| Score Range | Interpretation |
|-------------|----------------|
| 1.0 | Perfect clustering |
| 0.5 - 1.0 | Good structure |
| 0.25 - 0.5 | Weak structure |
| < 0.25 | Poor structure |

### Optimal K Selection

We evaluated both algorithms for K = 2 to 9 clusters:

#### K-Modes Results
| K | Cost | Silhouette Score |
|---|------|------------------|
| 2 | 491.00 | 0.3223 |
| 3 | 362.00 | 0.3009 |
| 4 | 290.00 | 0.2974 |
| 5 | 252.00 | 0.3012 |
| 6 | 216.00 | 0.3737 |
| 7 | 203.00 | 0.3719 |
| **8** | **185.00** | **0.4190** ✓ |
| 9 | 177.00 | 0.4008 |

**Optimal K for K-Modes: 8** (highest Silhouette Score)

#### K-Prototypes Results
| K | Cost | Silhouette Score |
|---|------|------------------|
| **2** | **1953.30** | **0.3062** ✓ |
| 3 | 1389.87 | 0.2688 |
| 4 | 1207.92 | 0.2574 |
| 5 | 1076.19 | 0.1984 |
| 6 | 965.98 | 0.1851 |
| 7 | 875.35 | 0.1772 |
| 8 | 791.10 | 0.1743 |
| 9 | 728.76 | 0.1795 |

**Optimal K for K-Prototypes: 2** (highest Silhouette Score)

---

## Graphical Representations

All visualizations color datapoints by their assigned cluster to reveal dependencies between attributes.

### 1. K-Modes Evaluation Plots
**File:** `kmodes_evaluation.png`

![K-Modes Evaluation](kmodes_evaluation.png)

- **Left**: Elbow method showing cost vs. number of clusters
- **Right**: Silhouette scores for different K values

---

### 2. K-Prototypes Evaluation Plots
**File:** `kprototypes_evaluation.png`

![K-Prototypes Evaluation](kprototypes_evaluation.png)

- **Left**: Elbow method for K-Prototypes
- **Right**: Silhouette scores showing optimal K=2

---

### 3. K-Modes Categorical Distribution
**File:** `kmodes_categorical_distribution.png`

![K-Modes Categorical](kmodes_categorical_distribution.png)

Shows how categorical features (Type, Origin, DriveTrain) are distributed across K-Modes clusters. Reveals patterns like:
- European cars predominantly in certain clusters
- SUVs grouped separately from Sedans

---

### 4. K-Prototypes Scatter Plots
**File:** `kprototypes_scatter_plots.png`

![K-Prototypes Scatter](kprototypes_scatter_plots.png)

Six scatter plots showing relationships between numerical features:
- MSRP vs Horsepower
- EngineSize vs Horsepower
- MPG_City vs MPG_Highway
- Weight vs Horsepower
- MSRP vs MPG_City
- EngineSize vs Weight

Each point colored by cluster assignment, revealing:
- **Cluster 0**: Lower-priced, fuel-efficient, lighter vehicles
- **Cluster 1**: Premium, powerful, heavier vehicles

---

### 5. K-Prototypes Box Plots
**File:** `kprototypes_boxplots.png`

![K-Prototypes Boxplots](kprototypes_boxplots.png)

Distribution of each numerical feature across clusters:
- Clear separation in MSRP, Horsepower, and Weight
- MPG values inversely related to cluster with larger engines

---

### 6. K-Prototypes Categorical Distribution
**File:** `kprototypes_categorical_distribution.png`

![K-Prototypes Categorical](kprototypes_categorical_distribution.png)

How categorical features distribute across K-Prototypes clusters:
- Cluster 0: Primarily Asian, Front-wheel drive Sedans
- Cluster 1: Mix of USA/European, Rear-wheel drive vehicles

---

### 7. Pairplot of Key Features
**File:** `kprototypes_pairplot.png`

![Pairplot](kprototypes_pairplot.png)

Comprehensive pairwise relationships between:
- MSRP
- Horsepower
- MPG_City
- Weight

Diagonal shows kernel density estimation (KDE) for each cluster.

---

### 8. Cluster Correlation Matrices
**File:** `cluster_correlations.png`

![Correlations](cluster_correlations.png)

Correlation heatmaps **within each cluster** showing:
- How feature relationships vary between clusters
- Strong positive correlations (red): MSRP-Horsepower, Weight-EngineSize
- Strong negative correlations (blue): MPG-Weight, MPG-Horsepower

---

## Results Summary

### K-Modes Cluster Profiles (Categorical Data)

| Cluster | Type | Origin | DriveTrain | Count |
|---------|------|--------|------------|-------|
| 0 | Sedan | Europe | All | 53 |
| 1 | Wagon | Europe | Front | 21 |
| 2 | SUV | Asia | All | 51 |
| 3 | Sedan | Europe | Front | 30 |
| 4 | Sports | USA | Rear | 64 |
| 5 | Sedan | Europe | Rear | 39 |
| 6 | Sedan | USA | Front | 84 |
| 7 | Sedan | Asia | Front | 86 |

### K-Prototypes Cluster Profiles (Mixed Data)

| Cluster | Count | Avg MSRP | Avg HP | Avg MPG City | Avg Weight | Dominant Type | Origin | DriveTrain |
|---------|-------|----------|--------|--------------|------------|---------------|--------|------------|
| 0 | 274 | $24,510 | ~170 | ~22 | 3,180 lbs | Sedan | Asia | Front |
| 1 | 154 | $47,480 | ~280 | ~17 | 4,286 lbs | Sedan | USA | Rear |

### Key Insights

1. **Two Natural Market Segments**: K-Prototypes reveals two main vehicle categories:
   - **Economy/Standard**: Lower-priced, fuel-efficient, front-wheel drive
   - **Premium/Performance**: Higher-priced, powerful, rear-wheel drive

2. **Regional Manufacturing Patterns**:
   - Asian manufacturers dominate economy segment
   - US/European manufacturers prominent in premium segment

3. **Feature Correlations**:
   - Strong positive: Price ↔ Horsepower ↔ Weight ↔ Engine Size
   - Strong negative: Fuel Efficiency ↔ Weight/Power

---

## How to Run

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn kmodes
```

### Execution
```bash
python main.py
```

### Output Files
| File | Description |
|------|-------------|
| `cars_clustered.csv` | Original data with cluster assignments |
| `kmodes_evaluation.png` | K-Modes performance plots |
| `kprototypes_evaluation.png` | K-Prototypes performance plots |
| `kmodes_categorical_distribution.png` | Categorical feature distribution (K-Modes) |
| `kprototypes_scatter_plots.png` | Numerical feature scatter plots |
| `kprototypes_boxplots.png` | Numerical feature box plots |
| `kprototypes_categorical_distribution.png` | Categorical feature distribution (K-Prototypes) |
| `kprototypes_pairplot.png` | Pairwise feature relationships |
| `cluster_correlations.png` | Within-cluster correlation heatmaps |

---

## Dependencies

```
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.12.0
scikit-learn>=1.0.0
kmodes>=0.12.0
```

---

## References

1. **K-Modes Algorithm**
   - [Analytics Vidhya: K-Modes Clustering Algorithm for Categorical Data](https://www.analyticsvidhya.com/blog/2021/06/kmodes-clustering-algorithm-for-categorical-data/)

2. **K-Means, K-Modes, and K-Prototype Comparison**
   - [Medium: K-Means, K-Modes and K-Prototype](https://medium.com/@reddyyashu20/k-means-kmodes-and-k-prototype-76537d84a669)

3. **Silhouette Score**
   - [Scikit-learn: Silhouette Score Documentation](https://scikit-learn.org/1.5/modules/generated/sklearn.metrics.silhouette_score.html)

4. **Original Papers**
   - Huang, Z. (1998). Extensions to the k-Means Algorithm for Clustering Large Data Sets with Categorical Values. Data Mining and Knowledge Discovery.

---

## Project Structure

```
ai/
├── main.py                              # Main analysis script
├── cars.csv                             # Input dataset
├── cars_clustered.csv                   # Output with cluster assignments
├── README.md                            # This documentation
├── kmodes_evaluation.png                # K-Modes evaluation plots
├── kprototypes_evaluation.png           # K-Prototypes evaluation plots
├── kmodes_categorical_distribution.png  # K-Modes categorical distribution
├── kprototypes_scatter_plots.png        # Scatter plots with cluster colors
├── kprototypes_boxplots.png             # Box plots by cluster
├── kprototypes_categorical_distribution.png  # K-Prototypes categorical distribution
├── kprototypes_pairplot.png             # Pairplot of key features
└── cluster_correlations.png             # Correlation matrices per cluster
```

---

## Author

Generated as part of a data mining and clustering analysis project.

## License

This project is for educational purposes.
