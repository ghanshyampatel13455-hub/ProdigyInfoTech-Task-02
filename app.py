import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="centered"
)

st.title("🛍️ Customer Segmentation Dashboard")
st.markdown("K-Means Clustering Analysis of Retail Customers")

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Sidebar
st.sidebar.header("Settings")

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)

# Dataset Preview
st.header("📊 Dataset Preview")
st.dataframe(df)

# Basic Statistics
st.header("📈 Dataset Statistics")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    st.metric(
        "Average Income",
        round(df["Annual Income (k$)"].mean(), 2)
    )

with col3:
    st.metric(
        "Average Spending Score",
        round(df["Spending Score (1-100)"].mean(), 2)
    )

# Feature Selection
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Elbow Method
st.header("📉 Elbow Method")

wcss = []

for i in range(1, 11):
    km = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=42
    )
    km.fit(X)
    wcss.append(km.inertia_)

fig1, ax1 = plt.subplots(figsize=(4,2.5))

ax1.plot(range(1, 11), wcss, marker="o")

ax1.set_title("Elbow Method")
ax1.set_xlabel("Number of Clusters")
ax1.set_ylabel("WCSS")

st.pyplot(fig1)


st.header("📈 Silhouette Score Method")

sil_scores = []

for k in range(2, 11):
    km = KMeans(
        n_clusters=k,
        random_state=42,
        init='k-means++'
    )

    labels = km.fit_predict(X)

    score = silhouette_score(X, labels)

    sil_scores.append(score)

fig, ax = plt.subplots(figsize=(4,2.5))

ax.plot(
    range(2,11),
    sil_scores,
    marker='o'
)

ax.set_title("Silhouette Score Method")
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("Silhouette Score")

st.pyplot(fig)

# KMeans Training
kmeans = KMeans(
    n_clusters=n_clusters,
    init="k-means++",
    random_state=42
)

clusters = kmeans.fit_predict(X)

df["Cluster"] = clusters

# Silhouette Score
if n_clusters > 1:
    score = silhouette_score(X, clusters)

    st.metric(
        "Silhouette Score",
        round(score, 3)
    )

# Customer Segmentation
st.header("🎯 Customer Segmentation")

fig2, ax2 = plt.subplots(figsize=(4.5,3))

scatter = ax2.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"],
    c=clusters
)

ax2.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    marker="X"
)

ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
ax2.set_title("Customer Clusters")

st.pyplot(fig2)

st.header("🔥 Cluster Centers Heatmap")

cluster_centers = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=[
        'Annual Income (k$)',
        'Spending Score (1-100)'
    ]
)
# Pairplot Style Graph

st.header("🔍 Feature Relationships")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16,5)
)

sns.scatterplot(
    data=df,
    x="Age",
    y="Annual Income (k$)",
    hue="Cluster",
    ax=axes[0]
)

axes[0].set_title("Age vs Income")

sns.scatterplot(
    data=df,
    x="Age",
    y="Spending Score (1-100)",
    hue="Cluster",
    ax=axes[1]
)

axes[1].set_title("Age vs Spending")

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    ax=axes[2]
)

axes[2].set_title("Income vs Spending")

plt.tight_layout()

st.pyplot(fig)


st.header("📦 Cluster Analysis")

fig, axes = plt.subplots(
   2,
    2,
    figsize=(6,4)
)

sns.boxplot(
    data=df,
    x="Cluster",
    y="Age",
    ax=axes[0,0]
)

axes[0,0].set_title("Age Distribution")

sns.boxplot(
    data=df,
    x="Cluster",
    y="Annual Income (k$)",
    ax=axes[0,1]
)

axes[0,1].set_title("Income Distribution")

sns.boxplot(
    data=df,
    x="Cluster",
    y="Spending Score (1-100)",
    ax=axes[1,0]
)

axes[1,0].set_title("Spending Distribution")

axes[1,1].axis("off")

plt.tight_layout()

st.pyplot(fig)


st.header("📦 Cluster Analysis")

cluster_summary = df.groupby("Cluster")[
    ["Age"]
].mean()

heatmap_data = pd.concat(
    [cluster_summary, cluster_centers],
    axis=1
)

fig, ax = plt.subplots(figsize=(4,2.5))

sns.heatmap(
    heatmap_data,
    annot=True,
    cmap="coolwarm",
    fmt=".0f",
    ax=ax
)

ax.set_title("Cluster Centers")

st.pyplot(fig)

# Cluster Sizes
st.header("📊 Cluster Size Distribution")

cluster_counts = df["Cluster"].value_counts().sort_index()

fig3, ax3 = plt.subplots(figsize=(4,2.5))

ax3.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

ax3.set_xlabel("Cluster")
ax3.set_ylabel("Customers")
ax3.set_title("Customers per Cluster")

st.pyplot(fig3)

# Gender Distribution
if "Gender" in df.columns:

    st.header("👨👩 Gender Distribution")

    gender_counts = df["Gender"].value_counts()

    fig4, ax4 = plt.subplots(figsize=(3,3))

    ax4.pie(
        gender_counts.values,
        labels=gender_counts.index,
        autopct="%1.1f%%"
    )

    st.pyplot(fig4)

# Cluster Summary
st.header("📋 Cluster Summary")

summary = df.groupby("Cluster")[
    ["Age",
     "Annual Income (k$)",
     "Spending Score (1-100)"]
].mean()

st.dataframe(summary)

# Customer Search
st.header("🔍 Customer Search")

search_id = st.number_input(
    "Enter Customer ID",
    min_value=1,
    max_value=len(df),
    value=1
)

result = df[df["CustomerID"] == search_id]

st.dataframe(result)

# Download CSV
st.header("⬇️ Download Results")

csv = df.to_csv(index=False)

st.download_button(
    "Download Clustered Data",
    csv,
    "clustered_customers.csv",
    "text/csv"
)

# Insights
st.header("💡 Business Insights")

st.markdown("""
- High Income + High Spending → Premium Customers
- High Income + Low Spending → Careful Customers
- Low Income + High Spending → Impulsive Buyers
- Low Income + Low Spending → Budget Customers
- Average Income + Average Spending → Regular Customers
""")