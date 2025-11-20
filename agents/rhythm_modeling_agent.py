"""
Rhythm Modeling Agent - 节律建模智能体
Builds 24-hour energy rhythm curves, detects phase shifts, and predicts energy patterns.

Agent Prompt:
"You are a circadian rhythm and energy pattern analyst. Your expertise includes:
- Building personalized 24-hour energy rhythm curves from multi-modal data
- Detecting phase shifts, afternoon dips, and circadian misalignment
- Predicting energy collapse windows and peak performance times
- Learning individual rhythm patterns and adaptation over time
- Output: Comprehensive rhythm profiles and energy forecasts
Goal: Create accurate, individualized energy rhythm models."
"""
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData, RhythmProfile
from modeling.circadian_analyzer import CircadianAnalyzer
from modeling.energy_predictor import EnergyPredictor
from modeling.pattern_detector import PatternDetector


class RhythmModelingAgent:
    """
    AI Agent for building comprehensive rhythm models.
    Combines circadian analysis, energy prediction, and pattern detection.
    """

    SYSTEM_PROMPT = """You are a circadian rhythm and energy pattern analyst. Your expertise includes:
- Building personalized 24-hour energy rhythm curves from multi-modal data
- Detecting phase shifts, afternoon dips, and circadian misalignment
- Predicting energy collapse windows and peak performance times
- Learning individual rhythm patterns and adaptation over time
- Output: Comprehensive rhythm profiles and energy forecasts
Goal: Create accurate, individualized energy rhythm models."""

    def __init__(self):
        """Initialize the Rhythm Modeling Agent."""
        self.logger = get_logger('rhythm_modeling_agent')
        self.logger.info("RhythmModelingAgent initialized with system prompt")

        # Initialize modeling components
        self.circadian_analyzer = CircadianAnalyzer()
        self.energy_predictor = EnergyPredictor()
        self.pattern_detector = PatternDetector()

        self.logger.info("All modeling components initialized")

    def build_rhythm_profile(
        self,
        user_id: str,
        sensor_data: List[SensorData],
        historical_phases: Optional[List] = None
    ) -> RhythmProfile:
        """
        Build comprehensive 24-hour rhythm profile for a user.

        Args:
            user_id: User identifier
            sensor_data: Recent sensor data (at least 48 hours recommended)
            historical_phases: Historical phase data for drift detection

        Returns:
            RhythmProfile with complete rhythm analysis
        """
        self.logger.info(f"Building rhythm profile for user {user_id}")
        self.logger.log_function_call('build_rhythm_profile', args=(user_id, len(sensor_data)))

        try:
            # 1. Analyze circadian phase
            self.logger.debug("Step 1: Analyzing circadian phase")
            phase_analysis = self.circadian_analyzer.analyze_circadian_phase(sensor_data)

            # 2. Detect rhythm drift if historical data available
            drift_info = {'drift_detected': False, 'stability': 1.0}
            if historical_phases and len(historical_phases) > 0:
                self.logger.debug("Step 2: Detecting rhythm drift")
                drift_info = self.circadian_analyzer.detect_rhythm_drift(historical_phases)

            # 3. Analyze light synchronization
            self.logger.debug("Step 3: Analyzing light synchronization")
            sync_analysis = self.circadian_analyzer.analyze_light_synchronization(sensor_data)

            # 4. Predict energy windows
            self.logger.debug("Step 4: Predicting energy patterns")
            energy_forecast = self.energy_predictor.predict_energy_curve(sensor_data, forecast_hours=24)

            # 5. Assess rhythm stability
            self.logger.debug("Step 5: Assessing rhythm stability")
            stability_metrics = self.pattern_detector.assess_rhythm_stability(sensor_data)

            # 6. Build comprehensive rhythm profile
            rhythm_profile = RhythmProfile(
                user_id=user_id,
                timestamp=datetime.now(),
                circadian_phase=phase_analysis['circadian_phase'],
                rhythm_amplitude=phase_analysis['amplitude'],
                stability_index=stability_metrics['stability_index'],
                peak_times=energy_forecast['peak_times'],
                low_energy_windows=energy_forecast['drop_windows'],
                phase_shift=phase_analysis['phase_shift'],
                sync_score=sync_analysis['sync_score']
            )

            # Log the complete profile
            self.logger.info(f"Rhythm profile built successfully for user {user_id}")
            self.logger.log_rhythm_analysis(user_id, rhythm_profile.to_dict())

            # Generate insights
            insights = self._generate_rhythm_insights(
                rhythm_profile,
                phase_analysis,
                drift_info,
                sync_analysis,
                energy_forecast
            )
            self.logger.info(f"Generated insights: {insights}")

            return rhythm_profile

        except Exception as e:
            self.logger.error(f"Failed to build rhythm profile for user {user_id}", exception=e)
            # Return default profile
            return self._create_default_profile(user_id)

    def detect_phase_shift(
        self,
        current_data: List[SensorData],
        baseline_phase: float
    ) -> Dict[str, any]:
        """
        Detect phase shift from baseline.

        Args:
            current_data: Current sensor data
            baseline_phase: User's baseline circadian phase

        Returns:
            Dictionary with shift detection results
        """
        self.logger.info("Detecting phase shift from baseline")

        try:
            # Analyze current phase
            phase_analysis = self.circadian_analyzer.analyze_circadian_phase(current_data)
            current_phase = phase_analysis['circadian_phase']

            # Calculate shift
            shift = (current_phase - baseline_phase + 12) % 24 - 12  # Normalize to [-12, 12]

            # Classify shift severity
            severity = self._classify_shift_severity(abs(shift))

            result = {
                'shift_detected': abs(shift) > 1.0,  # More than 1 hour
                'shift_hours': shift,
                'current_phase': current_phase,
                'baseline_phase': baseline_phase,
                'severity': severity,
                'recommendations': self._generate_shift_recommendations(shift)
            }

            self.logger.info("Phase shift detection completed", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to detect phase shift", exception=e)
            return {
                'shift_detected': False,
                'shift_hours': 0.0,
                'severity': 'none'
            }

    def predict_energy_patterns(
        self,
        user_id: str,
        sensor_data: List[SensorData],
        forecast_hours: int = 24
    ) -> Dict[str, any]:
        """
        Predict energy patterns and collapse windows.

        Args:
            user_id: User identifier
            sensor_data: Historical sensor data
            forecast_hours: Hours to forecast ahead

        Returns:
            Dictionary with energy predictions
        """
        self.logger.info(f"Predicting energy patterns for user {user_id}, {forecast_hours}h ahead")

        try:
            # Get energy predictions
            predictions = self.energy_predictor.predict_energy_curve(
                sensor_data,
                forecast_hours=forecast_hours
            )

            # Identify critical windows
            collapse_windows = [
                window for window in predictions.get('drop_windows', [])
                if 'severe' in str(window)
            ]

            # Generate recommendations
            recommendations = self._generate_energy_recommendations(
                predictions,
                collapse_windows
            )

            result = {
                'user_id': user_id,
                'forecast_hours': forecast_hours,
                'predictions': predictions,
                'collapse_risk_windows': collapse_windows,
                'peak_performance_times': predictions.get('peak_times', []),
                'recommendations': recommendations,
                'confidence': predictions.get('confidence', 0.5)
            }

            self.logger.log_data('energy_prediction', result, {'user_id': user_id})
            return result

        except Exception as e:
            self.logger.error(f"Failed to predict energy patterns for user {user_id}", exception=e)
            return {
                'user_id': user_id,
                'forecast_hours': forecast_hours,
                'predictions': {},
                'collapse_risk_windows': [],
                'recommendations': []
            }

    def learn_individual_patterns(
        self,
        user_id: str,
        historical_data: List[SensorData],
        min_days: int = 7
    ) -> Dict[str, any]:
        """
        Learn individual rhythm patterns and adaptation.

        Args:
            user_id: User identifier
            historical_data: Extended historical data
            min_days: Minimum days of data required

        Returns:
            Dictionary with learned patterns
        """
        self.logger.info(f"Learning individual patterns for user {user_id}")

        try:
            # Check data sufficiency
            if len(historical_data) < min_days * 24:
                self.logger.warning(f"Insufficient data: {len(historical_data)} points")
                return self._default_pattern_learning()

            # Model individual differences
            individual_model = self.pattern_detector.model_individual_differences(
                historical_data
            )

            # Detect abnormal patterns
            pattern_analysis = self.pattern_detector.detect_abnormal_patterns(
                historical_data
            )

            # Assess stability
            stability = self.pattern_detector.assess_rhythm_stability(
                historical_data,
                window_days=min_days
            )

            result = {
                'user_id': user_id,
                'individual_model': individual_model,
                'pattern_analysis': pattern_analysis,
                'stability': stability,
                'learning_confidence': self._calculate_learning_confidence(historical_data),
                'adaptation_recommendations': self._generate_adaptation_recommendations(
                    individual_model,
                    stability
                )
            }

            self.logger.log_data('pattern_learning', result, {'user_id': user_id})
            return result

        except Exception as e:
            self.logger.error(f"Failed to learn patterns for user {user_id}", exception=e)
            return self._default_pattern_learning()

    def _generate_rhythm_insights(
        self,
        profile: RhythmProfile,
        phase_analysis: Dict,
        drift_info: Dict,
        sync_analysis: Dict,
        energy_forecast: Dict
    ) -> str:
        """Generate human-readable insights from rhythm analysis."""
        insights = []

        # Phase insights
        if abs(profile.phase_shift) > 1.5:
            insights.append(f"Circadian phase shifted by {profile.phase_shift:.1f} hours")

        # Stability insights
        if profile.stability_index > 0.8:
            insights.append("Excellent rhythm stability")
        elif profile.stability_index < 0.5:
            insights.append("Poor rhythm stability, recommend consistent schedule")

        # Sync insights
        if sync_analysis['sync_score'] < 0.5:
            insights.append(f"Poor light synchronization: {sync_analysis.get('recommendation', '')}")

        # Energy insights
        if len(profile.low_energy_windows) > 2:
            insights.append(f"Multiple low energy windows detected: {len(profile.low_energy_windows)}")

        return " | ".join(insights) if insights else "Rhythm patterns within normal range"

    def _classify_shift_severity(self, shift_hours: float) -> str:
        """Classify severity of phase shift."""
        if shift_hours < 1.0:
            return "none"
        elif shift_hours < 2.0:
            return "mild"
        elif shift_hours < 3.0:
            return "moderate"
        else:
            return "severe"

    def _generate_shift_recommendations(self, shift: float) -> List[str]:
        """Generate recommendations for phase shift correction."""
        recommendations = []

        if shift > 2.0:
            recommendations.append("gradual_phase_advance")
            recommendations.append("increase_morning_light")
        elif shift < -2.0:
            recommendations.append("gradual_phase_delay")
            recommendations.append("reduce_evening_light")

        return recommendations

    def _generate_energy_recommendations(
        self,
        predictions: Dict,
        collapse_windows: List
    ) -> List[str]:
        """Generate energy management recommendations."""
        recommendations = []

        if len(collapse_windows) > 0:
            recommendations.append("schedule_breaks_during_low_energy_windows")

        if predictions.get('confidence', 0) < 0.5:
            recommendations.append("collect_more_data_for_accurate_predictions")

        peak_times = predictions.get('peak_times', [])
        if len(peak_times) > 0:
            recommendations.append(f"schedule_demanding_tasks_during_peaks")

        return recommendations

    def _generate_adaptation_recommendations(
        self,
        individual_model: Dict,
        stability: Dict
    ) -> List[str]:
        """Generate personalized adaptation recommendations."""
        recommendations = []

        chronotype = individual_model.get('chronotype', 'intermediate')
        if chronotype in ['extreme_morning', 'morning']:
            recommendations.append("schedule_important_work_in_morning")
        elif chronotype in ['extreme_evening', 'evening']:
            recommendations.append("schedule_important_work_in_afternoon_evening")

        if stability.get('stability_index', 0.5) < 0.6:
            recommendations.append("establish_consistent_sleep_schedule")
            recommendations.append("maintain_regular_meal_times")

        return recommendations

    def _calculate_learning_confidence(self, historical_data: List[SensorData]) -> float:
        """Calculate confidence in learned patterns."""
        # More data = higher confidence
        days_of_data = len(historical_data) / 24.0
        confidence = min(days_of_data / 30.0, 1.0)  # Max confidence at 30 days
        return confidence

    def _create_default_profile(self, user_id: str) -> RhythmProfile:
        """Create default rhythm profile when analysis fails."""
        return RhythmProfile(
            user_id=user_id,
            timestamp=datetime.now(),
            circadian_phase=12.0,
            rhythm_amplitude=0.5,
            stability_index=0.5,
            peak_times=["10:00", "15:00"],
            low_energy_windows=["13:00-15:00"],
            phase_shift=0.0,
            sync_score=0.5
        )

    def _default_pattern_learning(self) -> Dict[str, any]:
        """Return default pattern learning result."""
        return {
            'individual_model': {},
            'pattern_analysis': {},
            'stability': {},
            'learning_confidence': 0.0,
            'adaptation_recommendations': []
        }
