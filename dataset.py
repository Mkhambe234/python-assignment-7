import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set the style for better looking plots
plt.style.use('default')
sns.set_palette("husl")

# Task 1: Load and Explore the Dataset
print("="*50)
print("TASK 1: LOAD AND EXPLORE THE DATASET")
print("="*50)

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Display the first few rows
print("\nFirst 5 rows of the dataset:")
print(iris_df.head())

# Explore the structure of the dataset
print("\nDataset information:")
print(iris_df.info())

print("\nDataset shape:")
print(iris_df.shape)

# Check for missing values
print("\nMissing values in each column:")
print(iris_df.isnull().sum())

# Since there are no missing values in the Iris dataset, we'll demonstrate cleaning with a hypothetical example
print("\nSince there are no missing values in this dataset, no cleaning is needed.")
print("If there were missing values, we could use:")
print("- df.dropna() to remove rows with missing values")
print("- df.fillna(value) to fill missing values with a specific value")

# Task 2: Basic Data Analysis
print("\n" + "="*50)
print("TASK 2: BASIC DATA ANALYSIS")
print("="*50)

# Compute basic statistics
print("\nBasic statistics of numerical columns:")
print(iris_df.describe())

# Group by species and compute mean of numerical columns
print("\nMean values by species:")
species_means = iris_df.groupby('species').mean()
print(species_means)

# Identify patterns
print("\nInteresting findings:")
print("- Setosa species has significantly smaller petal dimensions")
print("- Virginica has the largest petals on average")
print("- Sepal dimensions are more similar across species than petal dimensions")

# Task 3: Data Visualization
print("\n" + "="*50)
print("TASK 3: DATA VISUALIZATION")
print("="*50)

# Create a figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')

# 1. Line chart showing trends (using index as pseudo-time)
axes[0, 0].plot(iris_df.index, iris_df['sepal length (cm)'], label='Sepal Length', color='blue')
axes[0, 0].plot(iris_df.index, iris_df['petal length (cm)'], label='Petal Length', color='red')
axes[0, 0].set_title('Trend of Sepal and Petal Lengths')
axes[0, 0].set_xlabel('Observation Index')
axes[0, 0].set_ylabel('Length (cm)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Bar chart showing comparison of numerical values across categories
species_means = iris_df.groupby('species').mean()
x = np.arange(len(species_means.index))
width = 0.35

axes[0, 1].bar(x - width/2, species_means['sepal length (cm)'], width, label='Sepal Length')
axes[0, 1].bar(x + width/2, species_means['petal length (cm)'], width, label='Petal Length')
axes[0, 1].set_title('Average Sepal and Petal Length by Species')
axes[0, 1].set_xlabel('Species')
axes[0, 1].set_ylabel('Length (cm)')
axes[0, 1].set_xticks(x)
axes[0, 1].set_xticklabels(species_means.index)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Histogram of a numerical column
axes[1, 0].hist(iris_df['sepal length (cm)'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
axes[1, 0].set_title('Distribution of Sepal Length')
axes[1, 0].set_xlabel('Sepal Length (cm)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].grid(True, alpha=0.3)

# 4. Scatter plot to visualize relationship between two numerical columns
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
for species in iris_df['species'].unique():
    species_data = iris_df[iris_df['species'] == species]
    axes[1, 1].scatter(species_data['sepal length (cm)'], 
                       species_data['petal length (cm)'], 
                       label=species, 
                       alpha=0.7,
                       color=colors[species])

axes[1, 1].set_title('Sepal Length vs Petal Length')
axes[1, 1].set_xlabel('Sepal Length (cm)')
axes[1, 1].set_ylabel('Petal Length (cm)')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Additional visualizations with Seaborn
print("\nGenerating additional visualizations with Seaborn...")

# Create a pairplot to show relationships between all variables
plt.figure(figsize=(12, 8))
sns.pairplot(iris_df, hue='species', palette='husl')
plt.suptitle('Pairplot of Iris Dataset by Species', y=1.02)
plt.show()

# Boxplot to show distribution of features by species
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
sns.boxplot(x='species', y='sepal length (cm)', data=iris_df, palette='husl')
plt.title('Sepal Length by Species')

plt.subplot(2, 2, 2)
sns.boxplot(x='species', y='sepal width (cm)', data=iris_df, palette='husl')
plt.title('Sepal Width by Species')

plt.subplot(2, 2, 3)
sns.boxplot(x='species', y='petal length (cm)', data=iris_df, palette='husl')
plt.title('Petal Length by Species')

plt.subplot(2, 2, 4)
sns.boxplot(x='species', y='petal width (cm)', data=iris_df, palette='husl')
plt.title('Petal Width by Species')

plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
numeric_df = iris_df.select_dtypes(include=[np.number])
correlation = numeric_df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Iris Dataset Features')
plt.show()

print("\nAnalysis complete! All visualizations have been displayed.")