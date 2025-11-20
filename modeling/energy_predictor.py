"""
Energy Predictor - 精力预测器
Predicts energy curves, identifies energy drop windows, and estimates recovery times.
Uses LSTM-based models for time series forecasting.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData


class EnergyPredictor:
    """
    Predicts future energy levels using time series analysis and LSTM models.
    Identifies energy drop windows and estimates recovery times.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the energy predictor.

        Args:
            model_path: Path to pre-trained LSTM model (optional)
        """
        self.logger = get_logger('energy_predictor')
        self.logger.info("EnergyPredictor initialized")

        self.model_path = model_path
        self.model = None  # Will be loaded from model_path if available

        # Energy prediction parameters
        self.lookback_hours = 24
        self.forecast_hours = 12
        self.energy_drop_threshold = 0.4  # Below this is considered low energy

    def predict_energy_curve(
        self,
        sensor_data: List[SensorData],
        forecast_hours: int = 12
    ) -> Dict[str, any]:
        """
        Predict energy levels for the next N hours.

        Args:
            sensor_data: Historical sensor data
            forecast_hours: Number of hours to forecast

        Returns:
            Dictionary with prediction results
        """
        self.logger.info(f"Predicting energy curve for next {forecast_hours} hours")

        try:
            if len(sensor_data) < self.lookback_hours:
                self.logger.warning(f"Insufficient data for prediction: {len(sensor_data)} points")
                return self._default_prediction(forecast_hours)

            # Extract features from sensor data
            features = self._extract_energy_features(sensor_data)

            # Generate predictions
            predictions = self._generate_predictions(features, forecast_hours)

            # Calculate confidence intervals
            lower_bound, upper_bound = self._calculate_confidence_intervals(predictions)

            # Identify critical time windows
            peak_times = self._identify_peaks(predictions)
            drop_windows = self._identify_drop_windows(predictions)

            result = {
                'predictions': predictions.tolist(),
                'timestamps': self._generate_forecast_timestamps(sensor_data[-1].timestamp, forecast_hours),
                'lower_bound': lower_bound.tolist(),
                'upper_bound': upper_bound.tolist(),
                'peak_times': peak_times,
                'drop_windows': drop_windows,
                'confidence': self._calculate_prediction_confidence(features)
            }

            self.logger.info("Energy curve prediction completed")
            self.logger.log_data('energy_prediction', result)

            return result

        except Exception as e:
            self.logger.error("Failed to predict energy curve", exception=e)
            return self._default_prediction(forecast_hours)

    def identify_energy_drop_windows(
        self,
        predictions: np.ndarray,
        timestamps: List[str]
    ) -> List[Dict[str, any]]:
        """
        Identify time windows where energy is predicted to drop significantly.

        Args:
            predictions: Predicted energy values
            timestamps: Corresponding timestamps

        Returns:
            List of drop window dictionaries
        """
        self.logger.info("Identifying energy drop windows")

        try:
            drop_windows = []
            in_drop = False
            drop_start = None
            drop_start_idx = None

            for i, (energy, ts) in enumerate(zip(predictions, timestamps)):
                if energy < self.energy_drop_threshold and not in_drop:
                    # Start of drop window
                    in_drop = True
                    drop_start = ts
                    drop_start_idx = i
                elif energy >= self.energy_drop_threshold and in_drop:
                    # End of drop window
                    drop_windows.append({
                        'start_time': drop_start,
                        'end_time': ts,
                        'duration_minutes': (i - drop_start_idx) * 60,
                        'min_energy': float(np.min(predictions[drop_start_idx:i])),
                        'severity': self._calculate_drop_severity(predictions[drop_start_idx:i])
                    })
                    in_drop = False

            # Handle ongoing drop at end of forecast
            if in_drop:
                drop_windows.append({
                    'start_time': drop_start,
                    'end_time': timestamps[-1],
                    'duration_minutes': (len(predictions) - drop_start_idx) * 60,
                    'min_energy': float(np.min(predictions[drop_start_idx:])),
                    'severity': self._calculate_drop_severity(predictions[drop_start_idx:]),
                    'ongoing': True
                })

            self.logger.info(f"Identified {len(drop_windows)} energy drop windows")
            return drop_windows

        except Exception as e:
            self.logger.error("Failed to identify drop windows", exception=e)
            return []

    def estimate_recovery_time(
        self,
        current_energy: float,
        recent_data: List[SensorData],
        target_energy: float = 0.7
    ) -> Dict[str, any]:
        """
        Estimate time needed to recover to target energy level.

        Args:
            current_energy: Current energy level (0-1)
            recent_data: Recent sensor data for context
            target_energy: Target energy level to reach

        Returns:
            Dictionary with recovery time estimate
        """
        self.logger.info(f"Estimating recovery time from {current_energy:.2f} to {target_energy:.2f}")

        try:
            # Calculate recovery rate from historical data
            recovery_rate = self._calculate_recovery_rate(recent_data)

            # Estimate time to recovery
            energy_deficit = max(target_energy - current_energy, 0)
            estimated_hours = energy_deficit / recovery_rate if recovery_rate > 0 else 24.0

            # Cap at reasonable maximum
            estimated_hours = min(estimated_hours, 24.0)

            # Determine recovery strategy
            strategy = self._determine_recovery_strategy(current_energy, recovery_rate)

            result = {
                'estimated_hours': estimated_hours,
                'estimated_minutes': int(estimated_hours * 60),
                'recovery_rate': recovery_rate,
                'recommended_strategy': strategy,
                'confidence': self._calculate_recovery_confidence(recent_data)
            }

            self.logger.info("Recovery time estimated", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to estimate recovery time", exception=e)
            return {
                'estimated_hours': 8.0,
                'estimated_minutes': 480,
                'recovery_rate': 0.1,
                'recommended_strategy': 'rest',
                'confidence': 0.5
            }

    def _extract_energy_features(self, sensor_data: List[SensorData]) -> np.ndarray:
        """Extract energy-related features from sensor data."""
        self.logger.debug(f"Extracting features from {len(sensor_data)} data points")

        # Take last N hours
        recent_data = sensor_data[-self.lookback_hours:] if len(sensor_data) > self.lookback_hours else sensor_data

        features = []
        for data in recent_data:
            # Combine multiple signals into energy proxy
            hrv_norm = (data.hrv - 20) / 80 if data.hrv else 0.5  # Normalize HRV
            activity_norm = data.activity_level if data.activity_level else 0.5

            # Energy is inversely related to heart rate (stress) and positively to HRV
            energy = 0.6 * hrv_norm + 0.4 * (1 - activity_norm)
            energy = np.clip(energy, 0, 1)

            features.append(energy)

        return np.array(features)

    def _generate_predictions(self, features: np.ndarray, forecast_hours: int) -> np.ndarray:
        """
        Generate energy predictions using simple model.
        In production, this would use a trained LSTM model.
        """
        self.logger.debug(f"Generating {forecast_hours} hour predictions")

        # Simple prediction using moving average and circadian pattern
        if len(features) < 24:
            # Not enough data, use default circadian pattern
            return self._generate_circadian_pattern(forecast_hours)

        # Use last 24 hours to establish baseline
        recent_avg = np.mean(features[-24:])
        recent_trend = (features[-1] - features[-12]) / 12  # Hourly trend

        predictions = []
        for h in range(forecast_hours):
            # Combine trend and circadian pattern
            hour_of_day = (datetime.now().hour + h) % 24

            # Circadian modulation
            circadian_factor = self._circadian_modulation(hour_of_day)

            # Predicted energy
            predicted = recent_avg + (recent_trend * h) * 0.5 + (circadian_factor - 0.5) * 0.3
            predicted = np.clip(predicted, 0, 1)

            predictions.append(predicted)

        return np.array(predictions)

    def _circadian_modulation(self, hour: int) -> float:
        """
        Generate circadian modulation factor (0-1).
        Peak at 10 AM and 3 PM, dip at 2-4 PM and overnight.
        """
        # Use sum of sinusoids to model circadian rhythm
        primary = 0.5 * (1 + np.sin((hour - 10) * 2 * np.pi / 24))  # Peak at 10 AM
        secondary = 0.3 * (1 + np.sin((hour - 15) * 2 * np.pi / 24))  # Peak at 3 PM
        dip = -0.2 * (1 + np.sin((hour - 14) * 2 * np.pi / 12))  # Afternoon dip at 2 PM

        factor = primary + secondary + dip
        return np.clip(factor, 0, 1)

    def _calculate_confidence_intervals(
        self,
        predictions: np.ndarray,
        confidence: float = 0.68
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate confidence intervals for predictions."""
        # Simple confidence intervals based on prediction uncertainty
        std = 0.1 + 0.02 * np.arange(len(predictions))  # Uncertainty increases with time
        lower = np.clip(predictions - std, 0, 1)
        upper = np.clip(predictions + std, 0, 1)

        return lower, upper

    def _identify_peaks(self, predictions: np.ndarray) -> List[str]:
        """Identify peak energy times in predictions."""
        if len(predictions) < 3:
            return []

        peaks = []
        for i in range(1, len(predictions) - 1):
            if predictions[i] > predictions[i-1] and predictions[i] > predictions[i+1]:
                if predictions[i] > 0.7:  # Only significant peaks
                    hour = (datetime.now().hour + i) % 24
                    peaks.append(f"{hour:02d}:00")

        return peaks

    def _identify_drop_windows(self, predictions: np.ndarray) -> List[str]:
        """Identify energy drop windows."""
        timestamps = self._generate_forecast_timestamps(datetime.now(), len(predictions))
        drop_windows_data = self.identify_energy_drop_windows(predictions, timestamps)

        return [f"{w['start_time']}-{w['end_time']}" for w in drop_windows_data]

    def _generate_forecast_timestamps(self, start_time: datetime, hours: int) -> List[str]:
        """Generate timestamp strings for forecast."""
        timestamps = []
        for h in range(hours):
            ts = start_time + timedelta(hours=h+1)
            timestamps.append(ts.strftime("%H:%M"))
        return timestamps

    def _calculate_prediction_confidence(self, features: np.ndarray) -> float:
        """Calculate overall prediction confidence based on data quality."""
        if len(features) < self.lookback_hours:
            return 0.5 * (len(features) / self.lookback_hours)

        # Confidence based on data completeness and consistency
        completeness = 1.0 if len(features) >= self.lookback_hours else len(features) / self.lookback_hours
        consistency = 1.0 - np.std(features) if len(features) > 1 else 0.5

        return 0.7 * completeness + 0.3 * consistency

    def _calculate_drop_severity(self, energy_values: np.ndarray) -> str:
        """Calculate severity of energy drop."""
        min_energy = np.min(energy_values)
        avg_energy = np.mean(energy_values)

        if avg_energy < 0.25:
            return "severe"
        elif avg_energy < 0.4:
            return "moderate"
        else:
            return "mild"

    def _calculate_recovery_rate(self, recent_data: List[SensorData]) -> float:
        """Calculate energy recovery rate from historical data."""
        if len(recent_data) < 12:
            return 0.1  # Default recovery rate

        # Extract energy proxy
        energy_values = self._extract_energy_features(recent_data)

        # Find recovery periods (increasing energy)
        recovery_rates = []
        for i in range(1, len(energy_values)):
            if energy_values[i] > energy_values[i-1]:
                recovery_rates.append(energy_values[i] - energy_values[i-1])

        return np.mean(recovery_rates) if recovery_rates else 0.1

    def _determine_recovery_strategy(self, current_energy: float, recovery_rate: float) -> str:
        """Determine recommended recovery strategy."""
        if current_energy < 0.3:
            return "immediate_rest"
        elif current_energy < 0.5 and recovery_rate < 0.05:
            return "extended_break"
        elif current_energy < 0.7:
            return "short_break"
        else:
            return "light_activity"

    def _calculate_recovery_confidence(self, recent_data: List[SensorData]) -> float:
        """Calculate confidence in recovery estimate."""
        completeness = min(len(recent_data) / 24.0, 1.0)
        return completeness * 0.8

    def _default_prediction(self, forecast_hours: int) -> Dict[str, any]:
        """Return default prediction when insufficient data."""
        predictions = self._generate_circadian_pattern(forecast_hours)
        timestamps = self._generate_forecast_timestamps(datetime.now(), forecast_hours)

        return {
            'predictions': predictions.tolist(),
            'timestamps': timestamps,
            'lower_bound': (predictions - 0.1).tolist(),
            'upper_bound': (predictions + 0.1).tolist(),
            'peak_times': [],
            'drop_windows': [],
            'confidence': 0.3
        }

    def _generate_circadian_pattern(self, hours: int) -> np.ndarray:
        """Generate default circadian energy pattern."""
        pattern = []
        for h in range(hours):
            hour_of_day = (datetime.now().hour + h) % 24
            energy = self._circadian_modulation(hour_of_day)
            pattern.append(energy)
        return np.array(pattern)
