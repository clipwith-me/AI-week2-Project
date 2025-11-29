"""
Supervised Learning Model: Air Quality Index (AQI) Prediction
==============================================================
This module implements a Random Forest Regressor to predict AQI values
based on environmental and human activity factors.

SDG 13: Climate Action - Air Quality Prediction
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import get_dataset, DataPreprocessor


class AQIPredictionModel:
    """
    Random Forest based model for predicting Air Quality Index.
    """

    def __init__(self, n_estimators=100, random_state=42):
        """
        Initialize the AQI prediction model.

        Args:
            n_estimators (int): Number of trees in the random forest
            random_state (int): Random seed for reproducibility
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        self.preprocessor = DataPreprocessor()
        self.feature_names = None
        self.metrics = {}

    def train(self, X_train, y_train):
        """
        Train the Random Forest model.

        Args:
            X_train: Training features
            y_train: Training target

        Returns:
            self: Trained model
        """
        print("Training Random Forest model...")
        self.model.fit(X_train, y_train)
        print("✓ Model training complete!")

        return self

    def predict(self, X):
        """
        Make predictions on new data.

        Args:
            X: Features to predict on

        Returns:
            np.array: Predicted AQI values
        """
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        """
        Evaluate model performance on test data.

        Args:
            X_test: Test features
            y_test: Test target

        Returns:
            dict: Performance metrics
        """
        print("\nEvaluating model performance...")

        # Make predictions
        y_pred = self.predict(X_test)

        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        # Calculate percentage accuracy (within ±10% of actual value)
        percentage_errors = np.abs((y_test - y_pred) / y_test) * 100
        accuracy_10pct = np.mean(percentage_errors <= 10) * 100

        self.metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2_Score': r2,
            'Accuracy_within_10pct': accuracy_10pct
        }

        # Print metrics
        print("\n" + "=" * 60)
        print("Model Performance Metrics")
        print("=" * 60)
        print(f"Mean Absolute Error (MAE):     {mae:.2f} AQI units")
        print(f"Root Mean Squared Error (RMSE): {rmse:.2f} AQI units")
        print(f"R² Score:                       {r2:.4f}")
        print(f"Predictions within ±10%:        {accuracy_10pct:.1f}%")
        print("=" * 60)

        return self.metrics

    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation to assess model stability.

        Args:
            X: Features
            y: Target
            cv (int): Number of folds

        Returns:
            dict: Cross-validation scores
        """
        print(f"\nPerforming {cv}-fold cross-validation...")

        scores = cross_val_score(self.model, X, y, cv=cv,
                                scoring='r2', n_jobs=-1)

        cv_results = {
            'mean_r2': scores.mean(),
            'std_r2': scores.std(),
            'scores': scores
        }

        print(f"Cross-validation R² Score: {scores.mean():.4f} (+/- {scores.std():.4f})")

        return cv_results

    def get_feature_importance(self):
        """
        Get feature importance from the trained model.

        Returns:
            pd.DataFrame: Feature importance scores
        """
        if self.feature_names is None:
            raise ValueError("Feature names not set. Train the model first.")

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df

    def plot_feature_importance(self, save_path=None):
        """
        Visualize feature importance.

        Args:
            save_path (str): Path to save the plot
        """
        importance_df = self.get_feature_importance()

        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title('Feature Importance for AQI Prediction', fontsize=16, fontweight='bold')
        plt.xlabel('Importance Score', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature importance plot saved to: {save_path}")

        plt.close()

    def plot_predictions(self, y_test, y_pred, save_path=None):
        """
        Visualize actual vs predicted values.

        Args:
            y_test: Actual values
            y_pred: Predicted values
            save_path (str): Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Scatter plot: Actual vs Predicted
        axes[0].scatter(y_test, y_pred, alpha=0.5, s=30, color='steelblue', edgecolors='black', linewidth=0.5)
        axes[0].plot([y_test.min(), y_test.max()],
                    [y_test.min(), y_test.max()],
                    'r--', lw=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual AQI', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Predicted AQI', fontsize=12, fontweight='bold')
        axes[0].set_title('Actual vs Predicted AQI Values', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Residual plot
        residuals = y_test - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=30, color='coral', edgecolors='black', linewidth=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted AQI', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Residuals (Actual - Predicted)', fontsize=12, fontweight='bold')
        axes[1].set_title('Residual Plot', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Prediction plot saved to: {save_path}")

        plt.close()

    def plot_performance_metrics(self, save_path=None):
        """
        Visualize model performance metrics.

        Args:
            save_path (str): Path to save the plot
        """
        if not self.metrics:
            raise ValueError("No metrics available. Evaluate the model first.")

        fig, ax = plt.subplots(figsize=(10, 6))

        metrics_to_plot = {
            'R² Score\n(higher is better)': self.metrics['R2_Score'],
            'MAE\n(lower is better)': self.metrics['MAE'],
            'RMSE\n(lower is better)': self.metrics['RMSE'],
            'Accuracy within ±10%\n(higher is better)': self.metrics['Accuracy_within_10pct']
        }

        colors = ['green', 'orange', 'red', 'blue']
        bars = ax.bar(metrics_to_plot.keys(), metrics_to_plot.values(), color=colors, alpha=0.7, edgecolor='black')

        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Model Performance Metrics', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontweight='bold')

        plt.xticks(rotation=0, ha='center')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Performance metrics plot saved to: {save_path}")

        plt.close()

    def save_model(self, path):
        """
        Save the trained model to disk.

        Args:
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"✓ Model saved to: {path}")

    def load_model(self, path):
        """
        Load a trained model from disk.

        Args:
            path (str): Path to the saved model
        """
        self.model = joblib.load(path)
        print(f"✓ Model loaded from: {path}")

        return self


def main():
    """
    Main function to demonstrate the supervised learning pipeline.
    """
    print("=" * 70)
    print("SUPERVISED LEARNING: AQI PREDICTION MODEL")
    print("SDG 13: Climate Action - Air Quality Monitoring")
    print("=" * 70)

    # Generate dataset
    print("\n1. Generating air quality dataset...")
    df = get_dataset(n_samples=1000, random_state=42)
    print(f"✓ Generated {len(df)} samples for {df['city'].nunique()} cities")

    # Prepare data
    print("\n2. Preparing features and target...")
    preprocessor = DataPreprocessor()
    X, y = preprocessor.prepare_features_target(df, target='AQI')
    print(f"✓ Features shape: {X.shape}")
    print(f"✓ Target shape: {y.shape}")

    # Split data
    print("\n3. Splitting data into train/test sets...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Testing set: {X_test.shape[0]} samples")

    # Initialize and train model
    print("\n4. Training Random Forest model...")
    model = AQIPredictionModel(n_estimators=100, random_state=42)
    model.feature_names = preprocessor.get_feature_names()
    model.train(X_train, y_train)

    # Cross-validation
    print("\n5. Performing cross-validation...")
    cv_results = model.cross_validate(X_train, y_train, cv=5)

    # Evaluate model
    print("\n6. Evaluating model on test set...")
    metrics = model.evaluate(X_test, y_test)

    # Feature importance
    print("\n7. Analyzing feature importance...")
    importance_df = model.get_feature_importance()
    print("\nTop 5 Most Important Features:")
    print(importance_df.head())

    # Create visualizations
    print("\n8. Creating visualizations...")
    os.makedirs('results', exist_ok=True)

    y_pred = model.predict(X_test)

    model.plot_feature_importance(save_path='results/feature_importance.png')
    model.plot_predictions(y_test, y_pred, save_path='results/prediction_results.png')
    model.plot_performance_metrics(save_path='results/performance_metrics.png')

    # Save model
    print("\n9. Saving trained model...")
    model.save_model('models/aqi_prediction_model.pkl')

    print("\n" + "=" * 70)
    print("✓ SUPERVISED LEARNING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    # Summary
    print("\n📊 SUMMARY:")
    print(f"   • Model Type: Random Forest Regressor")
    print(f"   • Training Samples: {len(X_train)}")
    print(f"   • Test Samples: {len(X_test)}")
    print(f"   • R² Score: {metrics['R2_Score']:.4f}")
    print(f"   • Mean Absolute Error: {metrics['MAE']:.2f} AQI units")
    print(f"   • Predictions within ±10%: {metrics['Accuracy_within_10pct']:.1f}%")
    print(f"   • Cross-validation R²: {cv_results['mean_r2']:.4f}")
    print("\n🌍 Impact: This model can help predict air quality levels,")
    print("   enabling early warnings and supporting climate action policies!")


if __name__ == "__main__":
    main()
