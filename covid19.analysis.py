"""
COVID-19 Dataset Analysis
Author: whitney 
Assignment: Frameworks_Assignment
File: covid19_analysis.py

"""

# -----------------------------
# Import Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# -----------------------------
# Part 1: Load and Explore Dataset
# -----------------------------
try:
    data = pd.read_csv("metadata.csv")
    print("✅ Data loaded successfully!")
except FileNotFoundError:
    print("❌ Error: metadata.csv not found. Please download from Kaggle.")
    exit()

# Show first rows
print("\n📊 First 5 rows:")
print(data.head())

# Show shape
print("\nShape (rows, columns):", data.shape)

# Data types
print("\nData Types:")
print(data.dtypes)

# Missing values
print("\nMissing values (Top 10):")
print(data.isnull().sum().sort_values(ascending=False).head(10))

# -----------------------------
# Part 2: Data Cleaning
# -----------------------------
# Drop rows with missing important values
cleaned = data.dropna(subset=["title", "publish_time"])

# Convert publish_time to datetime
cleaned["publish_time"] = pd.to_datetime(cleaned["publish_time"], errors="coerce")

# Extract year
cleaned["year"] = cleaned["publish_time"].dt.year

# Add abstract word count
cleaned["abstract_word_count"] = cleaned["abstract"].fillna("").apply(lambda x: len(x.split()))

print("\n✅ Data cleaned. New shape:", cleaned.shape)

# -----------------------------
# Part 3: Analysis & Visualization
# -----------------------------
# 1. Papers by year
papers_by_year = cleaned["year"].value_counts().sort_index()

plt.figure(figsize=(10, 5))
papers_by_year.plot(kind="line", marker="o", color="blue")
plt.title("Number of Publications by Year")
plt.xlabel("Year")
plt.ylabel("Number of Papers")
plt.grid(True)
plt.show()

# 2. Top Journals
top_journals = cleaned["journal"].value_counts().head(10)

plt.figure(figsize=(10, 5))
sns.barplot(x=top_journals.values, y=top_journals.index, palette="viridis")
plt.title("Top 10 Journals Publishing COVID-19 Research")
plt.xlabel("Number of Papers")
plt.ylabel("Journal")
plt.show()

# 3. Word Cloud of Titles
text = " ".join(cleaned["title"].dropna())
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Words in Paper Titles")
plt.show()

# 4. Papers by Source
plt.figure(figsize=(10, 5))
cleaned["source_x"].value_counts().head(10).plot(kind="bar", color="skyblue")
plt.title("Top Sources of Papers")
plt.xlabel("Source")
plt.ylabel("Count")
plt.show()

# -----------------------------
# Part 4: Findings
# -----------------------------
print("\n📝 Findings & Observations:")
print("- The dataset contains", cleaned.shape[0], "papers after cleaning.")
print("- Publications peaked in:", papers_by_year.idxmax(), "with", papers_by_year.max(), "papers.")
print("- The top journal is:", top_journals.index[0])
