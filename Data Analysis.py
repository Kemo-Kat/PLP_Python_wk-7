# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import numpy as np

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and Explore the Dataset
    """
    print("=" * 60)
    print("TASK 1: LOADING AND EXPLORING THE DATASET")
    print("=" * 60)
    
    try:
        # Load the Iris dataset
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = iris.target
        df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
        
        print("✅ Dataset loaded successfully!")
        print(f"📊 Dataset shape: {df.shape}")
        
        # Display first few rows
        print("\n👀 First 5 rows of the dataset:")
        print(df.head())
        
        # Explore dataset structure
        print("\n📋 Dataset information:")
        print(df.info())
        
        print("\n🔍 Data types:")
        print(df.dtypes)
        
        # Check for missing values
        print("\n❓ Missing values:")
        missing_values = df.isnull().sum()
        print(missing_values)
        
        # Since Iris dataset is clean, we'll demonstrate cleaning anyway
        if missing_values.sum() > 0:
            print("\n🧹 Cleaning missing values...")
            # Fill numerical columns with mean, categorical with mode
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    df[col].fillna(df[col].mean(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0], inplace=True)
            print("✅ Missing values handled!")
        else:
            print("✅ No missing values found! Dataset is clean.")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "=" * 60)
    print("TASK 2: BASIC DATA ANALYSIS")
    print("=" * 60)
    
    if df is None:
        print("❌ No data to analyze!")
        return
    
    # Basic statistics for numerical columns
    print("📈 Basic statistics for numerical columns:")
    print(df.describe())
    
    # Group by species and compute means
    print("\n🌺 Mean measurements by species:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional analysis - find patterns
    print("\n🔍 Interesting findings:")
    
    # Which species has the largest sepal length?
    max_sepal_length = species_means['sepal length (cm)'].idxmax()
    print(f"- {max_sepal_length.capitalize()} has the largest average sepal length")
    
    # Which species has the smallest petal width?
    min_petal_width = species_means['petal width (cm)'].idxmin()
    print(f"- {min_petal_width.capitalize()} has the smallest average petal width")
    
    # Correlation analysis
    numerical_df = df.select_dtypes(include=[np.number])
    correlation = numerical_df.corr()
    print(f"\n📊 Correlation matrix (numerical columns only):")
    print(correlation)
    
    # Find strongest correlation
    strongest_corr = correlation.unstack().sort_values(ascending=False)
    strongest_corr = strongest_corr[strongest_corr < 1.0].head(1)
    print(f"- Strongest positive correlation: {strongest_corr.index[0][0]} vs {strongest_corr.index[0][1]} = {strongest_corr.values[0]:.3f}")

def create_visualizations(df):
    """
    Task 3: Data Visualization
    """
    print("\n" + "=" * 60)
    print("TASK 3: DATA VISUALIZATION")
    print("=" * 60)
    
    if df is None:
        print("❌ No data to visualize!")
        return
    
    # Create a 2x2 grid of subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis - Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Line chart - Trends by species (using index as pseudo-time)
    print("📈 Creating line chart...")
    species_data = df.groupby('species')
    for species, data in species_data:
        axes[0, 0].plot(data.index, data['sepal length (cm)'], 
                       label=species.capitalize(), alpha=0.7)
    axes[0, 0].set_title('Sepal Length Trends by Species')
    axes[0, 0].set_xlabel('Observation Index')
    axes[0, 0].set_ylabel('Sepal Length (cm)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Bar chart - Average measurements by species
    print("📊 Creating bar chart...")
    species_means = df.groupby('species').mean()
    measurements = ['sepal length (cm)', 'sepal width (cm)', 
                   'petal length (cm)', 'petal width (cm)']
    
    x = np.arange(len(species_means.index))
    width = 0.2
    
    for i, measurement in enumerate(measurements):
        axes[0, 1].bar(x + i*width, species_means[measurement], 
                      width, label=measurement)
    
    axes[0, 1].set_title('Average Measurements by Species')
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Measurement (cm)')
    axes[0, 1].set_xticks(x + width*1.5)
    axes[0, 1].set_xticklabels([s.capitalize() for s in species_means.index])
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Histogram - Distribution of sepal length
    print("📊 Creating histogram...")
    axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, 
                   color='skyblue', edgecolor='black')
    axes[1, 0].set_title('Distribution of Sepal Length')
    axes[1, 0].set_xlabel('Sepal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add mean line
    mean_sepal = df['sepal length (cm)'].mean()
    axes[1, 0].axvline(mean_sepal, color='red', linestyle='--', 
                      label=f'Mean: {mean_sepal:.2f}cm')
    axes[1, 0].legend()
    
    # 4. Scatter plot - Sepal length vs Petal length
    print("📊 Creating scatter plot...")
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        axes[1, 1].scatter(species_data['sepal length (cm)'], 
                          species_data['petal length (cm)'],
                          label=species.capitalize(), 
                          alpha=0.7, color=colors[species])
    
    axes[1, 1].set_title('Sepal Length vs Petal Length')
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("✅ Visualizations saved as 'iris_analysis_visualizations.png'")
    plt.show()
    
    # Additional visualization: Correlation heatmap
    print("\n🔥 Creating additional correlation heatmap...")
    numerical_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(10, 8))
    sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', 
                center=0, square=True)
    plt.title('Correlation Heatmap of Numerical Features')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("✅ Correlation heatmap saved as 'correlation_heatmap.png'")
    plt.show()

def main():
    """
    Main function to run the complete analysis
    """
    print("🌺 IRIS DATASET ANALYSIS WITH PANDAS AND MATPLOTLIB")
    print("=" * 60)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    
    # Task 2: Basic data analysis
    basic_data_analysis(df)
    
    # Task 3: Data visualization
    create_visualizations(df)
    
    print("\n" + "=" * 60)
    print("🎉 ANALYSIS COMPLETE!")
    print("=" * 60)
    print("📋 Files created:")
    print("- iris_analysis_visualizations.png")
    print("- correlation_heatmap.png")
    print("\n📊 Key findings have been printed above.")
    print("Thank you for using the data analysis tool! 👋")

if __name__ == "__main__":
    main()