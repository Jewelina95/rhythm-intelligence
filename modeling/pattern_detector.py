"""
Pattern Detector - 模式检测器
Detects abnormal rhythm patterns, assesses rhythm stability, and models individual differences.
"""
import numpy as np
from scipy import stats
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData


class PatternDetector:
    """
    Detects patterns in circadian rhythms and identifies anomalies.
    Assesses rhythm stability and models individual differences.
    """

    def __init__(self):
        """Initialize the pattern detector."""
        self.logger = get_logger('pattern_detector')
        self.logger.info("PatternDetector initialized")

        # Pattern detection parameters
        self.min_pattern_days = 3
        self.anomaly_threshold = 2.5  # Standard deviations
        self.stability_window_days = 7

    def detect_abnormal_patterns(
        self,
        sensor_data: List[SensorData],
        user_baseline: Optional[Dict[str, float]] = None
    ) -> Dict[str, any]:
        """
        Detect abnormal rhythm patterns that deviate from baseline.

        Args:
            sensor_data: Recent sensor data
            user_baseline: User's baseline rhythm parameters (optional)

        Returns:
            Dictionary with detected anomalies
        """
        self.logger.info(f"Detecting abnormal patterns in {len(sensor_data)} data points")

        try:
            if len(sensor_data) < 24:
                self.logger.warning("Insufficient data for pattern detection")
                return {'anomalies_detected': False, 'patterns': []}

            # Group data by hour of day
            hourly_patterns = self._group_by_hour(sensor_data)

            # Detect anomalies in each hour
            anomalies = []

            for hour, data_points in hourly_patterns.items():
                if len(data_points) < 3:
                    continue

                # Calculate statistics for this hour
                values = np.array(data_points)
                mean = np.mean(values)
                std = np.std(values)

                # Check for anomalies (values outside 2.5 sigma)
                for i, value in enumerate(values):
                    z_score = abs((value - mean) / std) if std > 0 else 0

                    if z_score > self.anomaly_threshold:
                        anomalies.append({
                            'hour': hour,
                            'value': float(value),
                            'expected': float(mean),
                            'deviation': float(z_score),
                            'severity': self._classify_anomaly_severity(z_score)
                        })

            # Detect pattern shifts
            pattern_shifts = self._detect_pattern_shifts(hourly_patterns)

            # Detect irregular sleep-wake patterns
            sleep_irregularity = self._detect_sleep_irregularity(sensor_data)

            result = {
                'anomalies_detected': len(anomalies) > 0,
                'anomaly_count': len(anomalies),
                'anomalies': anomalies[:10],  # Top 10 anomalies
                'pattern_shifts': pattern_shifts,
                'sleep_irregularity': sleep_irregularity,
                'overall_stability': self._calculate_overall_stability(anomalies, pattern_shifts)
            }

            self.logger.info(f"Detected {len(anomalies)} anomalies")
            self.logger.log_data('pattern_detection', result)

            return result

        except Exception as e:
            self.logger.error("Failed to detect abnormal patterns", exception=e)
            return {'anomalies_detected': False, 'patterns': []}

    def assess_rhythm_stability(
        self,
        historical_data: List[SensorData],
        window_days: int = 7
    ) -> Dict[str, float]:
        """
        Assess rhythm stability over time.

        Args:
            historical_data: Historical sensor data
            window_days: Number of days to analyze

        Returns:
            Dictionary with stability metrics
        """
        self.logger.info(f"Assessing rhythm stability over {window_days} days")

        try:
            if len(historical_data) < window_days * 12:  # At least 12 points per day
                self.logger.warning("Insufficient data for stability assessment")
                return self._default_stability_metrics()

            # Calculate day-to-day consistency
            daily_patterns = self._extract_daily_patterns(historical_data)
            consistency_score = self._calculate_consistency(daily_patterns)

            # Calculate timing regularity (same times each day)
            timing_regularity = self._calculate_timing_regularity(historical_data)

            # Calculate amplitude stability
            amplitude_stability = self._calculate_amplitude_stability(daily_patterns)

            # Overall stability index
            stability_index = (
                0.4 * consistency_score +
                0.3 * timing_regularity +
                0.3 * amplitude_stability
            )

            result = {
                'stability_index': stability_index,
                'consistency_score': consistency_score,
                'timing_regularity': timing_regularity,
                'amplitude_stability': amplitude_stability,
                'classification': self._classify_stability(stability_index)
            }

            self.logger.info("Stability assessment completed", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to assess rhythm stability", exception=e)
            return self._default_stability_metrics()

    def model_individual_differences(
        self,
        user_data: List[SensorData],
        population_baseline: Optional[Dict] = None
    ) -> Dict[str, any]:
        """
        Model individual differences from population norms.

        Args:
            user_data: User's historical data
            population_baseline: Population baseline statistics (optional)

        Returns:
            Dictionary with individual difference metrics
        """
        self.logger.info("Modeling individual differences")

        try:
            if len(user_data) < 7 * 24:  # Need at least a week
                self.logger.warning("Insufficient data for individual modeling")
                return self._default_individual_model()

            # Calculate individual characteristics
            chronotype = self._determine_chronotype(user_data)
            sleep_duration_pref = self._calculate_sleep_preference(user_data)
            energy_pattern_type = self._classify_energy_pattern(user_data)
            stress_sensitivity = self._assess_stress_sensitivity(user_data)

            # Calculate deviation from population norms
            if population_baseline:
                deviation_score = self._calculate_population_deviation(
                    user_data,
                    population_baseline
                )
            else:
                deviation_score = 0.5

            result = {
                'chronotype': chronotype,
                'sleep_duration_preference': sleep_duration_pref,
                'energy_pattern_type': energy_pattern_type,
                'stress_sensitivity': stress_sensitivity,
                'population_deviation': deviation_score,
                'personalization_level': self._calculate_personalization_level(user_data)
            }

            self.logger.info("Individual modeling completed", **result)
            self.logger.log_data('individual_model', result)

            return result

        except Exception as e:
            self.logger.error("Failed to model individual differences", exception=e)
            return self._default_individual_model()

    def _group_by_hour(self, sensor_data: List[SensorData]) -> Dict[int, List[float]]:
        """Group sensor data by hour of day."""
        hourly_data = defaultdict(list)

        for data in sensor_data:
            hour = data.timestamp.hour
            # Use HRV as primary rhythm indicator
            if data.hrv:
                hourly_data[hour].append(data.hrv)

        return dict(hourly_data)

    def _classify_anomaly_severity(self, z_score: float) -> str:
        """Classify anomaly severity based on z-score."""
        if z_score > 4.0:
            return "critical"
        elif z_score > 3.0:
            return "high"
        elif z_score > 2.5:
            return "moderate"
        else:
            return "low"

    def _detect_pattern_shifts(self, hourly_patterns: Dict[int, List[float]]) -> List[Dict]:
        """Detect shifts in daily patterns."""
        shifts = []

        # Compare first half and second half of each hourly pattern
        for hour, values in hourly_patterns.items():
            if len(values) < 6:
                continue

            mid = len(values) // 2
            first_half = np.mean(values[:mid])
            second_half = np.mean(values[mid:])

            # Significant shift if difference > 20%
            if abs(second_half - first_half) / (first_half + 1e-8) > 0.2:
                shifts.append({
                    'hour': hour,
                    'shift_magnitude': float(second_half - first_half),
                    'shift_percentage': float((second_half - first_half) / (first_half + 1e-8) * 100)
                })

        return shifts

    def _detect_sleep_irregularity(self, sensor_data: List[SensorData]) -> Dict[str, any]:
        """Detect irregular sleep-wake patterns."""
        # Identify likely sleep periods (low activity, specific hours)
        sleep_times = []

        for data in sensor_data:
            hour = data.timestamp.hour
            # Sleep likely between 22:00 and 10:00 with low activity
            if (hour >= 22 or hour <= 10) and data.activity_level is not None:
                if data.activity_level < 0.2:
                    sleep_times.append(hour)

        if not sleep_times:
            return {'irregular': False, 'variability': 0.0}

        # Calculate variability in sleep timing
        variability = np.std(sleep_times) if len(sleep_times) > 1 else 0.0

        return {
            'irregular': variability > 2.0,
            'variability': float(variability),
            'consistency': float(max(0, 1.0 - variability / 4.0))
        }

    def _calculate_overall_stability(self, anomalies: List, pattern_shifts: List) -> float:
        """Calculate overall rhythm stability score."""
        # Fewer anomalies and shifts = higher stability
        anomaly_penalty = min(len(anomalies) * 0.02, 0.5)
        shift_penalty = min(len(pattern_shifts) * 0.05, 0.3)

        stability = 1.0 - anomaly_penalty - shift_penalty
        return max(0.0, stability)

    def _extract_daily_patterns(self, sensor_data: List[SensorData]) -> List[np.ndarray]:
        """Extract daily patterns from sensor data."""
        daily_patterns = []
        current_day_data = []
        current_date = None

        for data in sorted(sensor_data, key=lambda x: x.timestamp):
            date = data.timestamp.date()

            if current_date is None:
                current_date = date

            if date != current_date:
                # Start new day
                if len(current_day_data) >= 12:  # At least 12 data points
                    daily_patterns.append(np.array(current_day_data))
                current_day_data = []
                current_date = date

            if data.hrv:
                current_day_data.append(data.hrv)

        # Add last day
        if len(current_day_data) >= 12:
            daily_patterns.append(np.array(current_day_data))

        return daily_patterns

    def _calculate_consistency(self, daily_patterns: List[np.ndarray]) -> float:
        """Calculate day-to-day consistency."""
        if len(daily_patterns) < 2:
            return 0.5

        # Calculate correlation between consecutive days
        correlations = []
        for i in range(len(daily_patterns) - 1):
            # Resample to same length
            len1, len2 = len(daily_patterns[i]), len(daily_patterns[i+1])
            min_len = min(len1, len2)

            corr, _ = stats.pearsonr(
                daily_patterns[i][:min_len],
                daily_patterns[i+1][:min_len]
            )
            correlations.append(max(0, corr))  # Only positive correlations

        return np.mean(correlations) if correlations else 0.5

    def _calculate_timing_regularity(self, sensor_data: List[SensorData]) -> float:
        """Calculate regularity of timing (e.g., wake time, sleep time)."""
        # Extract daily peak times
        daily_peaks = defaultdict(list)

        for data in sensor_data:
            if data.hrv and data.hrv > 60:  # High HRV = likely active/awake
                date = data.timestamp.date()
                hour = data.timestamp.hour + data.timestamp.minute / 60.0
                daily_peaks[date].append(hour)

        if len(daily_peaks) < 3:
            return 0.5

        # Calculate variability in peak times
        peak_times = [min(peaks) for peaks in daily_peaks.values() if peaks]
        if len(peak_times) < 2:
            return 0.5

        variability = np.std(peak_times)
        regularity = max(0, 1.0 - variability / 4.0)  # Lower variability = higher regularity

        return regularity

    def _calculate_amplitude_stability(self, daily_patterns: List[np.ndarray]) -> float:
        """Calculate stability of rhythm amplitude."""
        if len(daily_patterns) < 2:
            return 0.5

        amplitudes = [np.max(pattern) - np.min(pattern) for pattern in daily_patterns]
        amplitude_cv = np.std(amplitudes) / (np.mean(amplitudes) + 1e-8)

        # Lower coefficient of variation = higher stability
        stability = max(0, 1.0 - amplitude_cv)

        return stability

    def _classify_stability(self, stability_index: float) -> str:
        """Classify stability level."""
        if stability_index > 0.8:
            return "excellent"
        elif stability_index > 0.6:
            return "good"
        elif stability_index > 0.4:
            return "moderate"
        else:
            return "poor"

    def _determine_chronotype(self, user_data: List[SensorData]) -> str:
        """Determine user's chronotype (morning lark, night owl, etc.)."""
        # Find average peak activity time
        active_hours = []

        for data in user_data:
            if data.activity_level and data.activity_level > 0.5:
                hour = data.timestamp.hour + data.timestamp.minute / 60.0
                active_hours.append(hour)

        if not active_hours:
            return "intermediate"

        avg_peak = np.mean(active_hours)

        if avg_peak < 8:
            return "extreme_morning"
        elif avg_peak < 10:
            return "morning"
        elif avg_peak < 16:
            return "intermediate"
        elif avg_peak < 20:
            return "evening"
        else:
            return "extreme_evening"

    def _calculate_sleep_preference(self, user_data: List[SensorData]) -> float:
        """Calculate preferred sleep duration in hours."""
        # Identify sleep periods
        sleep_durations = []
        in_sleep = False
        sleep_start = None

        for data in sorted(user_data, key=lambda x: x.timestamp):
            is_sleeping = (data.activity_level is not None and data.activity_level < 0.1)

            if is_sleeping and not in_sleep:
                sleep_start = data.timestamp
                in_sleep = True
            elif not is_sleeping and in_sleep:
                if sleep_start:
                    duration = (data.timestamp - sleep_start).total_seconds() / 3600
                    if 3 <= duration <= 12:  # Reasonable sleep duration
                        sleep_durations.append(duration)
                in_sleep = False

        return np.mean(sleep_durations) if sleep_durations else 8.0

    def _classify_energy_pattern(self, user_data: List[SensorData]) -> str:
        """Classify user's energy pattern type."""
        hourly_energy = defaultdict(list)

        for data in user_data:
            hour = data.timestamp.hour
            if data.hrv:
                hourly_energy[hour].append(data.hrv)

        # Calculate morning vs evening energy
        morning_energy = np.mean([np.mean(hourly_energy[h]) for h in range(6, 12) if h in hourly_energy] or [50])
        evening_energy = np.mean([np.mean(hourly_energy[h]) for h in range(18, 23) if h in hourly_energy] or [50])

        ratio = morning_energy / (evening_energy + 1e-8)

        if ratio > 1.3:
            return "morning_peaked"
        elif ratio < 0.7:
            return "evening_peaked"
        else:
            return "balanced"

    def _assess_stress_sensitivity(self, user_data: List[SensorData]) -> float:
        """Assess user's sensitivity to stress (0-1)."""
        # Higher HRV variability suggests higher stress sensitivity
        hrv_values = [d.hrv for d in user_data if d.hrv]

        if len(hrv_values) < 10:
            return 0.5

        hrv_cv = np.std(hrv_values) / (np.mean(hrv_values) + 1e-8)

        # Normalize to 0-1 range
        sensitivity = min(hrv_cv / 0.5, 1.0)

        return sensitivity

    def _calculate_population_deviation(
        self,
        user_data: List[SensorData],
        population_baseline: Dict
    ) -> float:
        """Calculate how much user deviates from population norms."""
        # Simplified calculation
        # In production, would compare against actual population statistics
        return 0.5

    def _calculate_personalization_level(self, user_data: List[SensorData]) -> float:
        """Calculate how much personalization is needed (0-1)."""
        # More data points = higher personalization level
        return min(len(user_data) / (30 * 24), 1.0)  # Max at 30 days of hourly data

    def _default_stability_metrics(self) -> Dict[str, float]:
        """Return default stability metrics."""
        return {
            'stability_index': 0.5,
            'consistency_score': 0.5,
            'timing_regularity': 0.5,
            'amplitude_stability': 0.5,
            'classification': 'unknown'
        }

    def _default_individual_model(self) -> Dict[str, any]:
        """Return default individual model."""
        return {
            'chronotype': 'intermediate',
            'sleep_duration_preference': 8.0,
            'energy_pattern_type': 'balanced',
            'stress_sensitivity': 0.5,
            'population_deviation': 0.5,
            'personalization_level': 0.0
        }
