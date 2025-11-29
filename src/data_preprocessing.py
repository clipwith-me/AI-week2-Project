"""
Data Generation and Preprocessing Module
==========================================
This module generates synthetic air quality data based on real-world patterns
and provides preprocessing utilities for machine learning models.

SDG 13: Climate Action - Air Quality Prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class AirQualityDataGenerator:
    """
    Generates synthetic air quality data for multiple cities.
    Data is based on realistic patterns observed in WHO air quality databases.
    """

    def __init__(self, n_samples=1000, random_state=42):
        """
        Initialize the data generator.

        Args:
            n_samples (int): Number of samples to generate
            random_state (int): Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)

        # City profiles with different pollution characteristics
        self.cities = {
            'Beijing': {'base_pollution': 150, 'industrial': 0.9, 'traffic': 0.85},
            'Delhi': {'base_pollution': 180, 'industrial': 0.8, 'traffic': 0.95},
            'Los Angeles': {'base_pollution': 80, 'industrial': 0.5, 'traffic': 0.8},
            'London': {'base_pollution': 70, 'industrial': 0.4, 'traffic': 0.7},
            'Tokyo': {'base_pollution': 65, 'industrial': 0.6, 'traffic': 0.75},
            'Mumbai': {'base_pollution': 160, 'industrial': 0.75, 'traffic': 0.9},
            'Shanghai': {'base_pollution': 140, 'industrial': 0.85, 'traffic': 0.8},
            'Sao Paulo': {'base_pollution': 90, 'industrial': 0.55, 'traffic': 0.85},
            'Mexico City': {'base_pollution': 110, 'industrial': 0.6, 'traffic': 0.88},
            'Cairo': {'base_pollution': 170, 'industrial': 0.7, 'traffic': 0.82},
            'Lagos': {'base_pollution': 155, 'industrial': 0.65, 'traffic': 0.87},
            'Istanbul': {'base_pollution': 95, 'industrial': 0.58, 'traffic': 0.73},
            'Moscow': {'base_pollution': 85, 'industrial': 0.62, 'traffic': 0.68},
            'Seoul': {'base_pollution': 100, 'industrial': 0.7, 'traffic': 0.78},
            'Jakarta': {'base_pollution': 145, 'industrial': 0.72, 'traffic': 0.89},
            'Sydney': {'base_pollution': 45, 'industrial': 0.3, 'traffic': 0.5},
            'Singapore': {'base_pollution': 55, 'industrial': 0.35, 'traffic': 0.55},
            'Dubai': {'base_pollution': 105, 'industrial': 0.68, 'traffic': 0.72},
            'Bangkok': {'base_pollution': 125, 'industrial': 0.63, 'traffic': 0.84},
            'Vancouver': {'base_pollution': 40, 'industrial': 0.25, 'traffic': 0.48}
        }

    def generate_data(self):
        """
        Generate synthetic air quality dataset.

        Returns:
            pd.DataFrame: Generated dataset with environmental features and AQI
        """
        data = []

        samples_per_city = self.n_samples // len(self.cities)

        for city_name, profile in self.cities.items():
            for _ in range(samples_per_city):
                # Environmental factors
                temperature = np.random.normal(25, 10)  # Celsius
                humidity = np.random.uniform(30, 90)  # Percentage
                wind_speed = np.random.exponential(15)  # km/h

                # Human activity factors
                traffic_density = np.random.uniform(0.3, 1.0) * profile['traffic']
                industrial_activity = np.random.uniform(0.4, 1.0) * profile['industrial']

                # Calculate pollutant levels based on factors
                # PM2.5: Fine particulate matter (most harmful)
                pm25 = (profile['base_pollution'] * 0.6 +
                       industrial_activity * 80 +
                       traffic_density * 60 -
                       wind_speed * 2 +
                       np.random.normal(0, 10))
                pm25 = max(0, pm25)

                # PM10: Coarse particulate matter
                pm10 = pm25 * 1.5 + np.random.normal(0, 15)
                pm10 = max(0, pm10)

                # NO2: Nitrogen dioxide (traffic related)
                no2 = traffic_density * 80 + np.random.normal(30, 10)
                no2 = max(0, no2)

                # SO2: Sulfur dioxide (industrial)
                so2 = industrial_activity * 60 + np.random.normal(20, 8)
                so2 = max(0, so2)

                # CO: Carbon monoxide
                co = (traffic_density * 4 + industrial_activity * 3 +
                     np.random.normal(1, 0.5))
                co = max(0, co)

                # O3: Ozone (increases with temperature and sunlight)
                o3 = max(0, temperature * 2 + (100 - humidity) * 0.5 +
                        np.random.normal(40, 10))

                # Calculate AQI (Air Quality Index)
                # Simplified AQI calculation based on PM2.5 and other pollutants
                aqi = self._calculate_aqi(pm25, pm10, no2, so2, co, o3)

                # Create sample
                sample = {
                    'city': city_name,
                    'temperature': round(temperature, 2),
                    'humidity': round(humidity, 2),
                    'wind_speed': round(wind_speed, 2),
                    'traffic_density': round(traffic_density, 3),
                    'industrial_activity': round(industrial_activity, 3),
                    'PM2.5': round(pm25, 2),
                    'PM10': round(pm10, 2),
                    'NO2': round(no2, 2),
                    'SO2': round(so2, 2),
                    'CO': round(co, 2),
                    'O3': round(o3, 2),
                    'AQI': round(aqi, 2)
                }

                data.append(sample)

        df = pd.DataFrame(data)

        # Add AQI category
        df['AQI_Category'] = df['AQI'].apply(self._categorize_aqi)

        return df

    def _calculate_aqi(self, pm25, pm10, no2, so2, co, o3):
        """
        Calculate Air Quality Index based on pollutant concentrations.
        Simplified version of EPA AQI calculation.

        Args:
            pm25, pm10, no2, so2, co, o3: Pollutant concentrations

        Returns:
            float: AQI value
        """
        # Calculate sub-indices for each pollutant
        aqi_pm25 = pm25 * 2  # PM2.5 has highest impact
        aqi_pm10 = pm10 * 0.8
        aqi_no2 = no2 * 0.5
        aqi_so2 = so2 * 0.4
        aqi_co = co * 15
        aqi_o3 = o3 * 0.6

        # AQI is the maximum of all sub-indices
        aqi = max(aqi_pm25, aqi_pm10, aqi_no2, aqi_so2, aqi_co, aqi_o3)

        return aqi

    def _categorize_aqi(self, aqi):
        """
        Categorize AQI value into standard categories.

        Args:
            aqi (float): AQI value

        Returns:
            str: AQI category
        """
        if aqi <= 50:
            return 'Good'
        elif aqi <= 100:
            return 'Moderate'
        elif aqi <= 150:
            return 'Unhealthy for Sensitive Groups'
        elif aqi <= 200:
            return 'Unhealthy'
        elif aqi <= 300:
            return 'Very Unhealthy'
        else:
            return 'Hazardous'


class DataPreprocessor:
    """
    Preprocesses air quality data for machine learning models.
    """

    def __init__(self):
        """Initialize the preprocessor."""
        self.scaler = StandardScaler()
        self.feature_columns = None

    def prepare_features_target(self, df, target='AQI', exclude_cols=None):
        """
        Prepare features and target for machine learning.

        Args:
            df (pd.DataFrame): Input dataframe
            target (str): Target column name
            exclude_cols (list): Columns to exclude from features

        Returns:
            tuple: (X, y) features and target
        """
        if exclude_cols is None:
            exclude_cols = ['city', 'AQI_Category', 'PM2.5', 'PM10', 'NO2',
                          'SO2', 'CO', 'O3']  # Exclude pollutants as they directly determine AQI

        # Select feature columns
        self.feature_columns = [col for col in df.columns
                               if col not in exclude_cols and col != target]

        X = df[self.feature_columns]
        y = df[target]

        return X, y

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.

        Args:
            X: Features
            y: Target
            test_size (float): Proportion of test set
            random_state (int): Random seed

        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        return train_test_split(X, y, test_size=test_size,
                               random_state=random_state)

    def scale_features(self, X_train, X_test):
        """
        Normalize features using StandardScaler.

        Args:
            X_train: Training features
            X_test: Testing features

        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        return X_train_scaled, X_test_scaled

    def get_feature_names(self):
        """
        Get the names of feature columns.

        Returns:
            list: Feature column names
        """
        return self.feature_columns


def get_dataset(n_samples=1000, random_state=42):
    """
    Convenience function to generate and return air quality dataset.

    Args:
        n_samples (int): Number of samples to generate
        random_state (int): Random seed

    Returns:
        pd.DataFrame: Generated dataset
    """
    generator = AirQualityDataGenerator(n_samples=n_samples,
                                       random_state=random_state)
    return generator.generate_data()


if __name__ == "__main__":
    # Test data generation
    print("=" * 70)
    print("Air Quality Data Generation - SDG 13: Climate Action")
    print("=" * 70)

    generator = AirQualityDataGenerator(n_samples=1000)
    df = generator.generate_data()

    print(f"\nGenerated {len(df)} samples for {df['city'].nunique()} cities")
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {', '.join(df.columns.tolist())}")

    print("\n" + "=" * 70)
    print("Dataset Statistics")
    print("=" * 70)
    print(df.describe())

    print("\n" + "=" * 70)
    print("AQI Category Distribution")
    print("=" * 70)
    print(df['AQI_Category'].value_counts().sort_index())

    print("\n" + "=" * 70)
    print("Sample Data (first 5 rows)")
    print("=" * 70)
    print(df.head())

    print("\n✓ Data generation successful!")
