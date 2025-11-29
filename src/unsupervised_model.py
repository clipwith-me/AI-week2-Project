"""
Unsupervised Learning Model: Pollution Pattern Clustering
==========================================================
This module implements K-Means clustering to group cities by their
pollution patterns, helping identify regions with similar air quality profiles.

SDG 13: Climate Action - Air Quality Analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import get_dataset


class PollutionClusteringModel:
    """
    K-Means based model for clustering cities by pollution patterns.
    """

    def __init__(self, n_clusters=3, random_state=42):
        """
        Initialize the clustering model.

        Args:
            n_clusters (int): Number of clusters
            random_state (int): Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.model = KMeans(n_clusters=n_clusters, random_state=random_state,
                           n_init=10)
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.feature_names = None
        self.cluster_labels = None
        self.cluster_profiles = None

    def prepare_clustering_features(self, df):
        """
        Prepare features for clustering analysis.

        Args:
            df (pd.DataFrame): Input dataframe

        Returns:
            tuple: (city_data, feature_matrix)
        """
        # Group by city to get average pollution profile
        city_features = df.groupby('city').agg({
            'temperature': 'mean',
            'humidity': 'mean',
            'wind_speed': 'mean',
            'traffic_density': 'mean',
            'industrial_activity': 'mean',
            'PM2.5': 'mean',
            'PM10': 'mean',
            'NO2': 'mean',
            'SO2': 'mean',
            'CO': 'mean',
            'O3': 'mean',
            'AQI': 'mean'
        }).reset_index()

        # Select features for clustering
        self.feature_names = ['AQI', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3',
                             'temperature', 'humidity', 'wind_speed',
                             'traffic_density', 'industrial_activity']

        X = city_features[self.feature_names].values

        return city_features, X

    def find_optimal_clusters(self, X, max_clusters=10):
        """
        Use elbow method and silhouette score to find optimal number of clusters.

        Args:
            X: Feature matrix
            max_clusters (int): Maximum number of clusters to test

        Returns:
            dict: Scores for different cluster numbers
        """
        print("Finding optimal number of clusters...")

        inertias = []
        silhouette_scores = []
        K_range = range(2, min(max_clusters + 1, len(X)))

        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X, labels))

        results = {
            'K': list(K_range),
            'inertia': inertias,
            'silhouette': silhouette_scores
        }

        # Find best K based on silhouette score
        best_k = K_range[np.argmax(silhouette_scores)]
        print(f"✓ Optimal number of clusters: {best_k}")
        print(f"   Silhouette Score: {max(silhouette_scores):.3f}")

        return results

    def train(self, X):
        """
        Train the K-Means clustering model.

        Args:
            X: Feature matrix

        Returns:
            self: Trained model
        """
        print(f"\nTraining K-Means clustering with {self.n_clusters} clusters...")

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Fit clustering model
        self.cluster_labels = self.model.fit_predict(X_scaled)

        # Calculate silhouette score
        silhouette = silhouette_score(X_scaled, self.cluster_labels)
        print(f"✓ Clustering complete! Silhouette Score: {silhouette:.3f}")

        return self

    def analyze_clusters(self, city_data):
        """
        Analyze and profile each cluster.

        Args:
            city_data (pd.DataFrame): City-level data with features

        Returns:
            pd.DataFrame: Cluster profiles
        """
        print("\nAnalyzing cluster profiles...")

        # Add cluster labels to data
        city_data['Cluster'] = self.cluster_labels

        # Calculate cluster profiles
        cluster_profiles = city_data.groupby('Cluster').agg({
            'AQI': ['mean', 'std', 'min', 'max'],
            'PM2.5': 'mean',
            'temperature': 'mean',
            'wind_speed': 'mean',
            'traffic_density': 'mean',
            'industrial_activity': 'mean'
        }).round(2)

        self.cluster_profiles = cluster_profiles

        # Name clusters based on pollution levels
        cluster_names = {}
        avg_aqis = city_data.groupby('Cluster')['AQI'].mean().sort_values()

        if len(avg_aqis) >= 3:
            cluster_names[avg_aqis.index[0]] = 'Low Pollution'
            cluster_names[avg_aqis.index[-1]] = 'High Pollution'
            for idx in avg_aqis.index[1:-1]:
                cluster_names[idx] = 'Moderate Pollution'
        else:
            for i, idx in enumerate(avg_aqis.index):
                cluster_names[idx] = f'Cluster {i}'

        city_data['Cluster_Name'] = city_data['Cluster'].map(cluster_names)

        # Print cluster summaries
        print("\n" + "=" * 70)
        print("CLUSTER PROFILES")
        print("=" * 70)

        for cluster_id in sorted(city_data['Cluster'].unique()):
            cluster_cities = city_data[city_data['Cluster'] == cluster_id]
            cluster_name = cluster_names[cluster_id]

            print(f"\n{cluster_name} (Cluster {cluster_id}):")
            print(f"  Cities: {', '.join(cluster_cities['city'].values)}")
            print(f"  Average AQI: {cluster_cities['AQI'].mean():.1f}")
            print(f"  Average PM2.5: {cluster_cities['PM2.5'].mean():.1f} µg/m³")
            print(f"  Average Wind Speed: {cluster_cities['wind_speed'].mean():.1f} km/h")
            print(f"  Average Traffic Density: {cluster_cities['traffic_density'].mean():.2f}")
            print(f"  Average Industrial Activity: {cluster_cities['industrial_activity'].mean():.2f}")

        print("=" * 70)

        return city_data

    def visualize_clusters_2d(self, X, city_data, save_path=None):
        """
        Visualize clusters in 2D using PCA.

        Args:
            X: Feature matrix
            city_data (pd.DataFrame): City data with cluster labels
            save_path (str): Path to save the plot
        """
        # Scale and reduce dimensions
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.fit_transform(X_scaled)

        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))

        # Define colors and markers for clusters
        colors = ['#2ecc71', '#f39c12', '#e74c3c', '#3498db', '#9b59b6']
        markers = ['o', 's', '^', 'D', 'v']

        # Plot each cluster
        for cluster_id in sorted(city_data['Cluster'].unique()):
            cluster_mask = city_data['Cluster'] == cluster_id
            cluster_name = city_data[cluster_mask]['Cluster_Name'].iloc[0]

            ax.scatter(X_pca[cluster_mask, 0],
                      X_pca[cluster_mask, 1],
                      c=colors[cluster_id % len(colors)],
                      marker=markers[cluster_id % len(markers)],
                      s=200,
                      alpha=0.7,
                      edgecolors='black',
                      linewidth=1.5,
                      label=cluster_name)

            # Add city labels
            for idx in city_data[cluster_mask].index:
                city_name = city_data.loc[idx, 'city']
                ax.annotate(city_name,
                           (X_pca[idx, 0], X_pca[idx, 1]),
                           fontsize=8,
                           alpha=0.8,
                           xytext=(5, 5),
                           textcoords='offset points')

        ax.set_xlabel('First Principal Component', fontsize=12, fontweight='bold')
        ax.set_ylabel('Second Principal Component', fontsize=12, fontweight='bold')
        ax.set_title('City Clustering by Pollution Patterns (PCA Visualization)',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Cluster visualization saved to: {save_path}")

        plt.close()

    def plot_cluster_comparison(self, city_data, save_path=None):
        """
        Create comparison plots for cluster characteristics.

        Args:
            city_data (pd.DataFrame): City data with cluster labels
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        features = ['AQI', 'PM2.5', 'wind_speed', 'traffic_density',
                   'industrial_activity', 'temperature']
        titles = ['Air Quality Index', 'PM2.5 Concentration',
                 'Wind Speed', 'Traffic Density',
                 'Industrial Activity', 'Temperature']

        for idx, (feature, title) in enumerate(zip(features, titles)):
            sns.boxplot(data=city_data, x='Cluster_Name', y=feature,
                       ax=axes[idx], palette='Set2')
            axes[idx].set_title(title, fontweight='bold')
            axes[idx].set_xlabel('')
            axes[idx].tick_params(axis='x', rotation=15)
            axes[idx].grid(True, alpha=0.3, axis='y')

        plt.suptitle('Cluster Comparison: Environmental and Activity Factors',
                    fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Cluster comparison plot saved to: {save_path}")

        plt.close()

    def plot_elbow_curve(self, results, save_path=None):
        """
        Plot elbow curve and silhouette scores.

        Args:
            results (dict): Results from find_optimal_clusters
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Elbow curve
        axes[0].plot(results['K'], results['inertia'], 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Inertia', fontsize=12, fontweight='bold')
        axes[0].set_title('Elbow Method', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)

        # Silhouette scores
        axes[1].plot(results['K'], results['silhouette'], 'ro-', linewidth=2, markersize=8)
        axes[1].set_xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Silhouette Score', fontsize=12, fontweight='bold')
        axes[1].set_title('Silhouette Score Analysis', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Elbow curve plot saved to: {save_path}")

        plt.close()

    def save_model(self, path):
        """
        Save the trained clustering model.

        Args:
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_data = {
            'kmeans': self.model,
            'scaler': self.scaler,
            'pca': self.pca,
            'n_clusters': self.n_clusters
        }
        joblib.dump(model_data, path)
        print(f"✓ Clustering model saved to: {path}")


def main():
    """
    Main function to demonstrate the unsupervised learning pipeline.
    """
    print("=" * 70)
    print("UNSUPERVISED LEARNING: POLLUTION PATTERN CLUSTERING")
    print("SDG 13: Climate Action - City Pollution Analysis")
    print("=" * 70)

    # Generate dataset
    print("\n1. Generating air quality dataset...")
    df = get_dataset(n_samples=1000, random_state=42)
    print(f"✓ Generated {len(df)} samples for {df['city'].nunique()} cities")

    # Prepare clustering features
    print("\n2. Preparing city-level features...")
    clustering_model = PollutionClusteringModel(n_clusters=3, random_state=42)
    city_data, X = clustering_model.prepare_clustering_features(df)
    print(f"✓ Created profiles for {len(city_data)} cities")
    print(f"✓ Feature matrix shape: {X.shape}")

    # Find optimal clusters
    print("\n3. Finding optimal number of clusters...")
    optimal_results = clustering_model.find_optimal_clusters(X, max_clusters=8)

    # Train clustering model
    print("\n4. Training K-Means clustering model...")
    clustering_model.train(X)

    # Analyze clusters
    print("\n5. Analyzing cluster profiles...")
    city_data = clustering_model.analyze_clusters(city_data)

    # Create visualizations
    print("\n6. Creating visualizations...")
    os.makedirs('results', exist_ok=True)

    clustering_model.visualize_clusters_2d(X, city_data,
                                           save_path='results/city_clusters.png')
    clustering_model.plot_cluster_comparison(city_data,
                                             save_path='results/cluster_comparison.png')
    clustering_model.plot_elbow_curve(optimal_results,
                                     save_path='results/elbow_analysis.png')

    # Save model
    print("\n7. Saving clustering model...")
    clustering_model.save_model('models/pollution_clustering_model.pkl')

    print("\n" + "=" * 70)
    print("✓ UNSUPERVISED LEARNING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    # Summary
    print("\n📊 SUMMARY:")
    print(f"   • Model Type: K-Means Clustering")
    print(f"   • Number of Clusters: {clustering_model.n_clusters}")
    print(f"   • Cities Analyzed: {len(city_data)}")
    print(f"   • Features Used: {len(clustering_model.feature_names)}")
    print("\n🌍 Impact: This clustering helps identify cities with similar")
    print("   pollution patterns, enabling targeted interventions and")
    print("   knowledge sharing between similar regions!")


if __name__ == "__main__":
    main()
