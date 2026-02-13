# clustering_customers (Unsupervised Learning)

This project applies KMeans clustering to segment customers based on income and spending behavior.

---

## Project Overview

- **Problem Type:** Unsupervised Learning (Clustering)
- **Algorithm:** KMeans
- **Optimal Clusters:** 5 (determined using Elbow Method)
- **Deployment:** Streamlit app on Hugging Face Spaces

---

## Dataset

Mall Customers dataset containing:

- Age
- Annual Income (k$)
- Spending Score (1-100)

Clustering was performed using:

- Annual Income (k$)
- Spending Score (1-100)

---

## Methodology

### EDA
Explored income and spending distributions and visualized relationships.

### Preprocessing
Standardized numerical features using StandardScaler.

### Modeling
Applied KMeans clustering and determined k=5 using the Elbow method.

### Visualization
Customer segments were clearly separable in 2D space.

---

## Deployment

Saved artifacts:
- `kmeans_customers.joblib`
- `scaler_customers.joblib`
- `feature_list.json`

Interactive clustering via Streamlit app.

---

## Conclusion

The model successfully segmented customers into five distinct groups based on purchasing behavior and income level.

This project demonstrates how unsupervised learning can uncover meaningful business insights without labeled data.

---

## Future Improvements

- Include Age in clustering
- Silhouette score optimization
- Compare with Hierarchical Clustering
