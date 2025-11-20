"""
Circadian Analyzer - 昼夜节律分析器
Analyzes circadian rhythms, phase detection, drift identification, and light synchronization.
"""
import numpy as np
from scipy import signal, fft
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData


class CircadianAnalyzer:
    """
    Analyzes circadian rhythm patterns using Fourier analysis and signal processing.
    Detects phase, amplitude, and synchronization with light exposure.
    """

    def __init__(self):
        """Initialize the circadian analyzer."""
        self.logger = get_logger('circadian_analyzer')
        self.logger.info("CircadianAnalyzer initialized")

        # Circadian period in hours (typical range: 23-25 hours)
        self.typical_period = 24.0
        self.period_range = (23.0, 25.0)

        # Phase reference (solar noon = 12:00)
        self.reference_phase = 12.0

    def analyze_circadian_phase(
        self,
        sensor_data: List[SensorData],
        reference_time: Optional[datetime] = None
    ) -> Dict[str, float]:
        """
        Detect circadian phase using Fourier analysis of physiological signals.

        Args:
            sensor_data: List of sensor data points over multiple days
            reference_time: Reference time for phase calculation (default: current time)

        Returns:
            Dictionary with phase analysis results
        """
        self.logger.info(f"Analyzing circadian phase for {len(sensor_data)} data points")

        try:
            if len(sensor_data) < 48:  # Need at least 2 days of hourly data
                self.logger.warning(f"Insufficient data points: {len(sensor_data)}")
                return self._default_phase_result()

            # Extract time series
            timestamps = [d.timestamp for d in sensor_data]
            hrv_series = np.array([d.hrv if d.hrv else 0 for d in sensor_data])
            temp_series = np.array([d.skin_temperature if d.skin_temperature else 0 for d in sensor_data])

            # Combine signals (weighted)
            combined_signal = 0.6 * self._normalize(hrv_series) + 0.4 * self._normalize(temp_series)

            # Perform Fourier analysis
            phase, amplitude, period = self._fourier_phase_detection(combined_signal)

            # Calculate phase shift from reference
            reference_time = reference_time or datetime.now()
            current_hour = reference_time.hour + reference_time.minute / 60.0
            phase_shift = (phase - current_hour + 12) % 24 - 12  # Normalize to [-12, 12]

            result = {
                'circadian_phase': phase,
                'amplitude': amplitude,
                'period': period,
                'phase_shift': phase_shift,
                'confidence': self._calculate_confidence(amplitude, len(sensor_data))
            }

            self.logger.info("Phase analysis completed", **result)
            self.logger.log_data('circadian_phase', result)

            return result

        except Exception as e:
            self.logger.error("Failed to analyze circadian phase", exception=e)
            return self._default_phase_result()

    def detect_rhythm_drift(
        self,
        historical_phases: List[Tuple[datetime, float]],
        window_days: int = 7
    ) -> Dict[str, any]:
        """
        Identify rhythm drift over time.

        Args:
            historical_phases: List of (timestamp, phase) tuples
            window_days: Window size for drift calculation

        Returns:
            Dictionary with drift analysis results
        """
        self.logger.info(f"Detecting rhythm drift over {len(historical_phases)} measurements")

        try:
            if len(historical_phases) < 3:
                self.logger.warning("Insufficient historical data for drift detection")
                return {'drift_detected': False, 'drift_rate': 0.0}

            # Sort by timestamp
            sorted_phases = sorted(historical_phases, key=lambda x: x[0])
            timestamps = np.array([(p[0] - sorted_phases[0][0]).total_seconds() / 3600 for p in sorted_phases])
            phases = np.array([p[1] for p in sorted_phases])

            # Linear regression to detect drift
            drift_rate = self._calculate_drift_rate(timestamps, phases)

            # Detect significant drift (> 30 minutes per week)
            drift_threshold = 0.5  # hours per week
            drift_detected = abs(drift_rate * 7 * 24) > drift_threshold

            result = {
                'drift_detected': drift_detected,
                'drift_rate': drift_rate,  # hours per hour
                'drift_per_week': drift_rate * 7 * 24,  # hours per week
                'stability': 1.0 - min(abs(drift_rate * 7 * 24), 1.0)
            }

            self.logger.info("Drift detection completed", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to detect rhythm drift", exception=e)
            return {'drift_detected': False, 'drift_rate': 0.0, 'stability': 0.5}

    def analyze_light_synchronization(
        self,
        sensor_data: List[SensorData],
        latitude: float = 40.0
    ) -> Dict[str, float]:
        """
        Analyze synchronization between circadian rhythm and light exposure.

        Args:
            sensor_data: Sensor data with light exposure measurements
            latitude: Geographic latitude for solar time calculation

        Returns:
            Dictionary with synchronization metrics
        """
        self.logger.info("Analyzing light synchronization")

        try:
            # Extract light exposure data
            light_data = [(d.timestamp, d.light_exposure) for d in sensor_data if d.light_exposure]

            if len(light_data) < 24:
                self.logger.warning("Insufficient light exposure data")
                return {'sync_score': 0.5, 'morning_light_exposure': 0.0, 'evening_light_exposure': 0.0}

            # Calculate morning (6-10 AM) and evening (8 PM - midnight) light exposure
            morning_light = self._calculate_time_window_light(light_data, 6, 10)
            evening_light = self._calculate_time_window_light(light_data, 20, 24)

            # Sync score: high morning light and low evening light is optimal
            morning_score = min(morning_light / 1000.0, 1.0)  # Normalize to 1000 lux
            evening_score = 1.0 - min(evening_light / 500.0, 1.0)  # Penalize evening light

            sync_score = 0.7 * morning_score + 0.3 * evening_score

            result = {
                'sync_score': sync_score,
                'morning_light_exposure': morning_light,
                'evening_light_exposure': evening_light,
                'recommendation': self._generate_light_recommendation(morning_light, evening_light)
            }

            self.logger.info("Light synchronization analysis completed", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to analyze light synchronization", exception=e)
            return {'sync_score': 0.5, 'morning_light_exposure': 0.0, 'evening_light_exposure': 0.0}

    def _fourier_phase_detection(self, signal_data: np.ndarray) -> Tuple[float, float, float]:
        """
        Detect circadian phase using Fourier transform.

        Returns:
            (phase in hours, amplitude, period in hours)
        """
        self.logger.debug("Performing Fourier phase detection")

        # Remove DC component
        signal_data = signal_data - np.mean(signal_data)

        # Compute FFT
        fft_result = fft.fft(signal_data)
        frequencies = fft.fftfreq(len(signal_data), d=1.0)  # Assuming hourly samples

        # Find peak in circadian frequency range
        circadian_freq_range = (1.0 / self.period_range[1], 1.0 / self.period_range[0])
        mask = (np.abs(frequencies) >= circadian_freq_range[0]) & (np.abs(frequencies) <= circadian_freq_range[1])

        if not np.any(mask):
            self.logger.warning("No circadian frequency found in signal")
            return 12.0, 0.5, 24.0

        # Get dominant frequency
        masked_fft = np.abs(fft_result[mask])
        masked_freqs = frequencies[mask]

        peak_idx = np.argmax(masked_fft)
        dominant_freq = masked_freqs[peak_idx]
        amplitude = masked_fft[peak_idx] / len(signal_data)

        # Calculate period and phase
        period = 1.0 / abs(dominant_freq) if dominant_freq != 0 else 24.0
        phase_rad = np.angle(fft_result[mask][peak_idx])
        phase = (phase_rad / (2 * np.pi) * period) % 24

        self.logger.debug(f"Detected phase: {phase:.2f}h, amplitude: {amplitude:.4f}, period: {period:.2f}h")

        return phase, amplitude, period

    def _calculate_drift_rate(self, timestamps: np.ndarray, phases: np.ndarray) -> float:
        """Calculate phase drift rate using linear regression."""
        # Unwrap phases to handle 24-hour wraparound
        unwrapped_phases = np.unwrap(phases * 2 * np.pi / 24) * 24 / (2 * np.pi)

        # Linear regression
        coefficients = np.polyfit(timestamps, unwrapped_phases, 1)
        drift_rate = coefficients[0]  # slope = hours per hour

        return drift_rate

    def _calculate_time_window_light(
        self,
        light_data: List[Tuple[datetime, float]],
        start_hour: int,
        end_hour: int
    ) -> float:
        """Calculate average light exposure in a time window."""
        window_readings = [
            lux for ts, lux in light_data
            if start_hour <= ts.hour < end_hour
        ]

        return np.mean(window_readings) if window_readings else 0.0

    def _generate_light_recommendation(self, morning_light: float, evening_light: float) -> str:
        """Generate light exposure recommendation."""
        if morning_light < 500:
            return "increase_morning_light"
        elif evening_light > 300:
            return "reduce_evening_light"
        else:
            return "maintain_current_pattern"

    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """Normalize data to [0, 1] range."""
        if len(data) == 0 or np.std(data) == 0:
            return data
        return (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)

    def _calculate_confidence(self, amplitude: float, n_samples: int) -> float:
        """Calculate confidence score based on amplitude and sample size."""
        amplitude_score = min(amplitude * 2, 1.0)  # Normalize amplitude
        sample_score = min(n_samples / 168.0, 1.0)  # 1 week of hourly data = 168 points
        return 0.7 * amplitude_score + 0.3 * sample_score

    def _default_phase_result(self) -> Dict[str, float]:
        """Return default phase result when analysis fails."""
        return {
            'circadian_phase': 12.0,
            'amplitude': 0.5,
            'period': 24.0,
            'phase_shift': 0.0,
            'confidence': 0.0
        }
