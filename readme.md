<div align="center">

# 🛍️ Customer Segmentation using K-Means Clustering

### Prodigy InfoTech — Machine Learning Internship | Task 01

[![Live Demo](https://img.shields.io/badge/🌐_Live_Demo-prodigy--ml--task--01.netlify.app-6c8fff?style=for-the-badge)](https://prodigy-ml-task-01.netlify.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Netlify](https://img.shields.io/badge/Deployed_on-Netlify-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://netlify.com)

<br/>

> Unsupervised Machine Learning applied to mall customer purchase history —
> discovering **5 distinct behavioral segments** from **200 customers** using K-Means Clustering.

</div>

---

## 📌 Project Overview

This project is **Task 1** of my Machine Learning Internship at **Prodigy InfoTech**. The goal is to implement a **K-Means Clustering algorithm** to segment retail store customers based on their purchase history (Annual Income and Spending Score).

The final output is a fully interactive web dashboard built with **Python, Streamlit, HTML, CSS, and Chart.js**, deployed live on **Netlify**.

---

## 🌐 Live Demo

🔗 **[https://prodigy-ml-task-01.netlify.app/](https://prodigy-ml-task-01.netlify.app/)**

The website features:
- 📊 Interactive scatter plot with cluster highlighting
- 📈 Elbow Method & Silhouette Score charts
- 🕸️ Radar chart for cluster profiling
- 📋 Searchable & filterable customer data table
- 💡 Business insights for each segment
- 📱 Fully responsive mobile-friendly design

---

## 📊 Dataset

| Detail | Info |
|--------|------|
| **Source** | [Kaggle — Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) |
| **File** | `Mall_Customers.csv` |
| **Records** | 200 customers |
| **Features** | CustomerID, Gender, Age, Annual Income (k$), Spending Score (1–100) |
| **Target** | Unsupervised (no labels) |

---

## 🧠 How K-Means Works

```
1. Choose K  →  Determined K=5 using Elbow Method + Silhouette Analysis
2. Initialize →  Place K centroids using K-Means++ strategy
3. Assign     →  Each customer → nearest centroid (Euclidean distance)
4. Update     →  Recompute centroids as mean of assigned points
5. Repeat     →  Steps 3–4 until convergence
6. Evaluate   →  Silhouette Score = 0.5547 ✅
```

---

## 🎯 Cluster Results (K = 5)

| Cluster | Segment | Customers | Avg Income | Avg Spending | Avg Age |
|---------|---------|-----------|------------|--------------|---------|
| 🌟 | **High Income, High Spend** | 39 | $86.5k | 82.1 | 32.7 yrs |
| 💼 | **High Income, Low Spend** | 35 | $88.2k | 17.1 | 41.1 yrs |
| 🛍️ | **Low Income, High Spend** | 22 | $25.7k | 79.4 | 25.3 yrs |
| 💰 | **Low Income, Low Spend** | 23 | $26.3k | 20.9 | 45.2 yrs |
| 📊 | **Average Customers** | 81 | $55.3k | 49.5 | 42.7 yrs |

> **Silhouette Score: 0.5547** — indicating well-separated, meaningful clusters.

---

## 💡 Business Insights

| Segment | Strategy |
|---------|----------|
| 🌟 High Income, High Spend | VIP loyalty programs, exclusive previews, premium bundles |
| 💼 High Income, Low Spend | Personalized recommendations, luxury events to convert potential |
| 🛍️ Low Income, High Spend | EMI options, value packs, budget-friendly loyalty rewards |
| 💰 Low Income, Low Spend | Discounts, seasonal sales, essential product focus |
| 📊 Average Customers | Standard campaigns, upselling, consistent engagement |

---

## 🛠️ Tech Stack

### Machine Learning & Data
| Library | Purpose |
|---------|---------|
| `scikit-learn` | KMeans, StandardScaler, silhouette_score |
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting charts |
| `seaborn` | Statistical visualizations |

### Web & Dashboard
| Technology | Purpose |
|------------|---------|
| `Streamlit` | Interactive Python web app |
| `HTML5 / CSS3` | Website structure and styling |
| `JavaScript` | Interactivity and logic |
| `Chart.js` | 6 interactive charts (scatter, elbow, radar, bar, etc.) |
| `Google Fonts` | Space Grotesk + JetBrains Mono |
| `Netlify` | Deployment and hosting |

---

## 📈 Charts & Visualizations

The dashboard includes **6 interactive charts**:

1. **Scatter Plot** — Income vs Spending Score, color-coded by cluster (clickable!)
2. **Elbow Method Chart** — WCSS Inertia vs K to find the optimal number of clusters
3. **Silhouette Score Chart** — Cluster quality score for each K value
4. **Cluster Size Bar Chart** — Customer count per segment
5. **Gender Distribution Chart** — Male vs Female breakdown per cluster
6. **Radar Chart** — Normalized multi-feature comparison across all 5 clusters

---

## 🗂️ Project Structure

```
PRODIGY_ML_TASK01/
│
├── Mall_Customers.csv          # Dataset (Kaggle)
├── kmeans_clustering.py        # Core ML script
├── app.py                      # Streamlit app
├── index.html                  # Interactive website
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🚀 Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/ghanshyam-patel/PRODIGY_ML_TASK01.git
cd PRODIGY_ML_TASK01
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Python Script
```bash
python kmeans_clustering.py
```

### 4. Launch Streamlit App
```bash
streamlit run app.py
```

### 5. Open the Website
Just open `index.html` in any browser — or visit the live demo above!

---

## 📦 Requirements

```txt
pandas
numpy
scikit-learn
matplotlib
seaborn
streamlit
```

Install all at once:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit
```

---

## 🔑 Key Code — K-Means Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load dataset
df = pd.read_csv('Mall_Customers.csv')

# Feature selection
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal K using Elbow Method
inertias = []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

# Train final model with K=5
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Evaluate
score = silhouette_score(X_scaled, df['Cluster'])
print(f"Silhouette Score: {score:.4f}")  # → 0.5547
```

---

## 📚 What I Learned

- How **unsupervised learning** works without labeled data
- Choosing optimal K using **Elbow Method** and **Silhouette Analysis**
- Importance of **feature scaling** before clustering
- Translating ML results into **actionable business insights**
- Building and deploying an **interactive ML dashboard**

---

## 🤝 Acknowledgements

- **[Prodigy InfoTech](https://prodigyinfotech.dev/)** — for providing this internship opportunity
- **[Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)** — for the Mall Customers dataset
- **[scikit-learn](https://scikit-learn.org/)** — for the ML toolkit

---

## 👤 Author

<div align="center">

**GHANSHYAM PATEL**
B.Tech — Artificial Intelligence & Data Science | 7th Semester

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/ghanshyam-patel-3a8679307)
[![Live Project](https://img.shields.io/badge/🌐_Live_Project-View_Here-6c8fff?style=for-the-badge)](https://prodigy-ml-task-01.netlify.app/)

</div>

---

<div align="center">

⭐ **If you found this project helpful, please give it a star!** ⭐

*Made with ❤️ during ML Internship at Prodigy InfoTech*

</div>

