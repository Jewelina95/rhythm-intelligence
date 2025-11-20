"""
Cognitive Risk Agent - 认知风险评估智能体
Assesses cognitive fatigue risk, identifies attention decline windows, and generates early warnings.

Agent Prompt:
"You are a cognitive fatigue and risk assessment specialist. Your role:
- Analyze current biometric state against established rhythm patterns
- Identify fatigue risk levels, misalignment indicators, and recovery deficits
- Predict cognitive performance decline and energy crash probability
- Generate risk scores (0-1) with categorization (fatigue/misalignment/collapse)
- Output: Real-time risk assessments and early warning signals
Focus: Proactive detection of energy state deterioration."
"""
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData, RiskAssessment, RiskType, RhythmProfile


class CognitiveRiskAgent:
    """
    AI Agent for cognitive risk assessment.
    Monitors fatigue, misalignment, and collapse risks.
    """

    SYSTEM_PROMPT = """You are a cognitive fatigue and risk assessment specialist. Your role:
- Analyze current biometric state against established rhythm patterns
- Identify fatigue risk levels, misalignment indicators, and recovery deficits
- Predict cognitive performance decline and energy crash probability
- Generate risk scores (0-1) with categorization (fatigue/misalignment/collapse)
- Output: Real-time risk assessments and early warning signals
Focus: Proactive detection of energy state deterioration."""

    def __init__(self):
        """Initialize the Cognitive Risk Agent."""
        self.logger = get_logger('cognitive_risk_agent')
        self.logger.info("CognitiveRiskAgent initialized with system prompt")

        # Risk thresholds
        self.fatigue_hrv_threshold = 30  # Low HRV indicates fatigue
        self.high_activity_threshold = 0.8  # Prolonged high activity = fatigue risk
        self.misalignment_threshold = 2.0  # Hours of circadian misalignment

    def assess_current_risk(
        self,
        user_id: str,
        current_data: SensorData,
        rhythm_profile: RhythmProfile,
        recent_history: Optional[List[SensorData]] = None
    ) -> RiskAssessment:
        """
        Assess current cognitive risk state.

        Args:
            user_id: User identifier
            current_data: Current sensor readings
            rhythm_profile: User's established rhythm profile
            recent_history: Recent sensor data for trend analysis

        Returns:
            RiskAssessment with comprehensive risk analysis
        """
        self.logger.info(f"Assessing cognitive risk for user {user_id}")
        self.logger.log_function_call('assess_current_risk', args=(user_id,))

        try:
            # 1. Calculate individual risk components
            fatigue_risk = self._assess_fatigue_risk(current_data, recent_history)
            misalignment_risk = self._assess_misalignment_risk(
                current_data,
                rhythm_profile
            )
            collapse_risk = self._assess_collapse_risk(current_data, recent_history)
            recovery_deficit = self._assess_recovery_deficit(recent_history)

            # 2. Determine dominant risk type
            risk_scores = {
                RiskType.FATIGUE: fatigue_risk,
                RiskType.MISALIGNMENT: misalignment_risk,
                RiskType.COLLAPSE_RISK: collapse_risk,
                RiskType.RECOVERY_DEFICIT: recovery_deficit
            }

            dominant_risk_type = max(risk_scores.items(), key=lambda x: x[1])[0]
            overall_risk_score = max(risk_scores.values())

            # 3. Predict duration and confidence
            predicted_duration = self._predict_risk_duration(
                dominant_risk_type,
                overall_risk_score,
                rhythm_profile
            )

            confidence = self._calculate_risk_confidence(
                current_data,
                recent_history,
                rhythm_profile
            )

            # 4. Generate recommendations
            recommendations = self._generate_risk_recommendations(
                dominant_risk_type,
                overall_risk_score,
                risk_scores
            )

            # 5. Create risk assessment
            risk_assessment = RiskAssessment(
                user_id=user_id,
                timestamp=current_data.timestamp,
                current_risk_score=overall_risk_score,
                risk_type=dominant_risk_type,
                predicted_duration=predicted_duration,
                confidence=confidence,
                risk_factors={k.value: v for k, v in risk_scores.items()},
                recommendations=recommendations
            )

            # Log assessment
            self.logger.info(f"Risk assessment completed: {dominant_risk_type.value}, score: {overall_risk_score:.2f}")
            self.logger.log_risk_assessment(user_id, risk_assessment.to_dict())

            return risk_assessment

        except Exception as e:
            self.logger.error(f"Failed to assess risk for user {user_id}", exception=e)
            return self._create_default_assessment(user_id, current_data.timestamp)

    def detect_attention_decline(
        self,
        user_id: str,
        sensor_data: List[SensorData],
        window_hours: int = 4
    ) -> Dict[str, any]:
        """
        Identify windows of attention decline.

        Args:
            user_id: User identifier
            sensor_data: Recent sensor data
            window_hours: Time window to analyze

        Returns:
            Dictionary with attention decline analysis
        """
        self.logger.info(f"Detecting attention decline for user {user_id}")

        try:
            if len(sensor_data) < window_hours:
                self.logger.warning("Insufficient data for attention analysis")
                return {'decline_detected': False}

            # Calculate attention proxy from HRV and activity
            attention_scores = []
            timestamps = []

            for data in sensor_data[-window_hours:]:
                # Attention correlates with moderate HRV and sustained focus
                if data.hrv:
                    attention = self._calculate_attention_score(data)
                    attention_scores.append(attention)
                    timestamps.append(data.timestamp)

            if len(attention_scores) < 2:
                return {'decline_detected': False}

            # Detect declining trend
            decline_detected, decline_rate = self._detect_declining_trend(attention_scores)

            # Identify critical periods
            critical_periods = self._identify_critical_attention_periods(
                attention_scores,
                timestamps
            )

            result = {
                'decline_detected': decline_detected,
                'decline_rate': decline_rate,
                'current_attention_level': attention_scores[-1] if attention_scores else 0.5,
                'critical_periods': critical_periods,
                'recommendation': self._generate_attention_recommendation(
                    decline_detected,
                    attention_scores[-1] if attention_scores else 0.5
                )
            }

            self.logger.info("Attention decline detection completed", **result)
            return result

        except Exception as e:
            self.logger.error("Failed to detect attention decline", exception=e)
            return {'decline_detected': False}

    def generate_early_warning(
        self,
        user_id: str,
        current_data: SensorData,
        risk_trajectory: List[float],
        rhythm_profile: RhythmProfile
    ) -> Dict[str, any]:
        """
        Generate early warning signals for impending energy crashes.

        Args:
            user_id: User identifier
            current_data: Current sensor data
            risk_trajectory: Recent risk score history
            rhythm_profile: User's rhythm profile

        Returns:
            Dictionary with early warning information
        """
        self.logger.info(f"Generating early warning for user {user_id}")

        try:
            # Analyze risk trajectory
            warning_triggered = False
            warning_level = "none"
            time_to_critical = None

            if len(risk_trajectory) >= 3:
                # Check if risk is rapidly increasing
                recent_increase = risk_trajectory[-1] - risk_trajectory[-3]

                if recent_increase > 0.2:  # Significant increase
                    warning_triggered = True
                    warning_level = self._classify_warning_level(risk_trajectory[-1])

                    # Estimate time to critical state
                    if recent_increase > 0:
                        rate = recent_increase / 3  # Per time unit
                        critical_threshold = 0.8
                        time_to_critical = int((critical_threshold - risk_trajectory[-1]) / rate)

            # Generate intervention recommendations
            interventions = self._generate_intervention_recommendations(
                warning_level,
                current_data,
                rhythm_profile
            )

            result = {
                'warning_triggered': warning_triggered,
                'warning_level': warning_level,
                'current_risk': risk_trajectory[-1] if risk_trajectory else 0.0,
                'risk_trend': 'increasing' if len(risk_trajectory) >= 2 and risk_trajectory[-1] > risk_trajectory[-2] else 'stable',
                'time_to_critical_minutes': max(0, time_to_critical) if time_to_critical else None,
                'recommended_interventions': interventions,
                'urgency': self._calculate_urgency(warning_level, time_to_critical)
            }

            self.logger.log_data('early_warning', result, {'user_id': user_id})

            if warning_triggered:
                self.logger.warning(f"Early warning triggered for user {user_id}: {warning_level}")

            return result

        except Exception as e:
            self.logger.error("Failed to generate early warning", exception=e)
            return {
                'warning_triggered': False,
                'warning_level': 'none',
                'recommended_interventions': []
            }

    def _assess_fatigue_risk(
        self,
        current_data: SensorData,
        recent_history: Optional[List[SensorData]]
    ) -> float:
        """Assess fatigue risk from biometric indicators."""
        risk_factors = []

        # Low HRV indicates fatigue
        if current_data.hrv:
            hrv_risk = max(0, 1.0 - (current_data.hrv / 100.0))  # Normalize
            risk_factors.append(hrv_risk * 0.4)

        # Prolonged high activity leads to fatigue
        if recent_history and len(recent_history) >= 4:
            recent_activity = [d.activity_level for d in recent_history[-4:] if d.activity_level]
            if len(recent_activity) >= 3:
                avg_activity = np.mean(recent_activity)
                if avg_activity > self.high_activity_threshold:
                    risk_factors.append(0.3)

        # Heart rate elevation (if available)
        if current_data.heart_rate:
            if current_data.heart_rate > 90:  # Elevated resting heart rate
                risk_factors.append(0.2)

        return min(sum(risk_factors), 1.0) if risk_factors else 0.3

    def _assess_misalignment_risk(
        self,
        current_data: SensorData,
        rhythm_profile: RhythmProfile
    ) -> float:
        """Assess circadian misalignment risk."""
        current_hour = current_data.timestamp.hour + current_data.timestamp.minute / 60.0

        # Check if current time is in low energy window
        in_low_window = self._is_in_low_energy_window(current_hour, rhythm_profile)

        # Check phase shift magnitude
        phase_shift_risk = min(abs(rhythm_profile.phase_shift) / 4.0, 1.0)

        # Check synchronization score
        sync_risk = 1.0 - rhythm_profile.sync_score

        # Combine factors
        risk = 0.4 * phase_shift_risk + 0.3 * sync_risk
        if in_low_window:
            risk += 0.3

        return min(risk, 1.0)

    def _assess_collapse_risk(
        self,
        current_data: SensorData,
        recent_history: Optional[List[SensorData]]
    ) -> float:
        """Assess risk of energy collapse."""
        risk = 0.0

        # Very low HRV
        if current_data.hrv and current_data.hrv < 25:
            risk += 0.5

        # Declining trend in energy indicators
        if recent_history and len(recent_history) >= 6:
            hrv_values = [d.hrv for d in recent_history[-6:] if d.hrv]
            if len(hrv_values) >= 4:
                trend = np.polyfit(range(len(hrv_values)), hrv_values, 1)[0]
                if trend < -2:  # Declining
                    risk += 0.3

        # Time of day factor (afternoon dip)
        hour = current_data.timestamp.hour
        if 13 <= hour <= 15:  # Afternoon dip period
            risk += 0.2

        return min(risk, 1.0)

    def _assess_recovery_deficit(
        self,
        recent_history: Optional[List[SensorData]]
    ) -> float:
        """Assess recovery deficit from sleep/rest."""
        if not recent_history or len(recent_history) < 24:
            return 0.3

        # Check for adequate low-activity periods (rest/sleep)
        rest_periods = sum(1 for d in recent_history[-24:] if d.activity_level and d.activity_level < 0.2)

        # Expect at least 6-8 hours of low activity in 24 hours
        expected_rest_hours = 7
        rest_ratio = rest_periods / expected_rest_hours

        deficit = max(0, 1.0 - rest_ratio)

        return min(deficit, 1.0)

    def _predict_risk_duration(
        self,
        risk_type: RiskType,
        risk_score: float,
        rhythm_profile: RhythmProfile
    ) -> int:
        """Predict how long the risk state will last (minutes)."""
        if risk_type == RiskType.AFTERNOON_DIP:
            return 90  # Typical afternoon dip duration

        elif risk_type == RiskType.FATIGUE:
            # Fatigue duration depends on severity
            if risk_score > 0.7:
                return 180  # Severe fatigue
            else:
                return 60  # Moderate fatigue

        elif risk_type == RiskType.MISALIGNMENT:
            # Misalignment persists until corrected
            return 240

        elif risk_type == RiskType.COLLAPSE_RISK:
            return 120  # Urgent state

        else:
            return 90  # Default

    def _calculate_risk_confidence(
        self,
        current_data: SensorData,
        recent_history: Optional[List[SensorData]],
        rhythm_profile: RhythmProfile
    ) -> float:
        """Calculate confidence in risk assessment."""
        confidence_factors = []

        # Data completeness
        if current_data.hrv:
            confidence_factors.append(0.3)
        if current_data.activity_level is not None:
            confidence_factors.append(0.2)

        # Historical data availability
        if recent_history and len(recent_history) >= 24:
            confidence_factors.append(0.3)

        # Rhythm profile quality
        if rhythm_profile.stability_index > 0.6:
            confidence_factors.append(0.2)

        return sum(confidence_factors)

    def _generate_risk_recommendations(
        self,
        risk_type: RiskType,
        risk_score: float,
        risk_factors: Dict[RiskType, float]
    ) -> List[str]:
        """Generate actionable recommendations based on risk."""
        recommendations = []

        if risk_type == RiskType.FATIGUE and risk_score > 0.6:
            recommendations.append("take_immediate_break")
            recommendations.append("reduce_cognitive_load")

        if risk_type == RiskType.MISALIGNMENT:
            recommendations.append("adjust_schedule_to_rhythm")
            recommendations.append("optimize_light_exposure")

        if risk_type == RiskType.COLLAPSE_RISK:
            recommendations.append("urgent_rest_required")
            recommendations.append("avoid_demanding_tasks")

        if risk_factors.get(RiskType.RECOVERY_DEFICIT, 0) > 0.5:
            recommendations.append("prioritize_sleep_tonight")

        return recommendations

    def _calculate_attention_score(self, data: SensorData) -> float:
        """Calculate attention score from sensor data."""
        score = 0.5  # Default

        if data.hrv:
            # Moderate HRV (40-70) indicates good attention
            if 40 <= data.hrv <= 70:
                score = 0.8
            elif data.hrv < 40:
                score = 0.4
            else:
                score = 0.6

        return score

    def _detect_declining_trend(self, scores: List[float]) -> tuple[bool, float]:
        """Detect declining trend in scores."""
        if len(scores) < 3:
            return False, 0.0

        # Linear regression
        x = np.arange(len(scores))
        slope = np.polyfit(x, scores, 1)[0]

        # Declining if slope is negative and significant
        declining = slope < -0.05

        return declining, float(slope)

    def _identify_critical_attention_periods(
        self,
        scores: List[float],
        timestamps: List[datetime]
    ) -> List[Dict]:
        """Identify periods with critically low attention."""
        critical_periods = []

        for i, (score, ts) in enumerate(zip(scores, timestamps)):
            if score < 0.4:  # Critical threshold
                critical_periods.append({
                    'timestamp': ts.strftime("%H:%M"),
                    'attention_level': score,
                    'severity': 'critical' if score < 0.3 else 'low'
                })

        return critical_periods

    def _generate_attention_recommendation(
        self,
        decline_detected: bool,
        current_level: float
    ) -> str:
        """Generate recommendation for attention management."""
        if current_level < 0.3:
            return "immediate_break_required"
        elif decline_detected:
            return "schedule_break_soon"
        elif current_level < 0.5:
            return "reduce_task_complexity"
        else:
            return "maintain_current_activity"

    def _classify_warning_level(self, risk_score: float) -> str:
        """Classify warning level based on risk score."""
        if risk_score > 0.8:
            return "critical"
        elif risk_score > 0.6:
            return "high"
        elif risk_score > 0.4:
            return "moderate"
        else:
            return "low"

    def _generate_intervention_recommendations(
        self,
        warning_level: str,
        current_data: SensorData,
        rhythm_profile: RhythmProfile
    ) -> List[str]:
        """Generate intervention recommendations."""
        interventions = []

        if warning_level == "critical":
            interventions.append("stop_current_activity")
            interventions.append("rest_immediately")

        elif warning_level == "high":
            interventions.append("take_15min_break")
            interventions.append("light_physical_activity")

        elif warning_level == "moderate":
            interventions.append("schedule_break_within_30min")

        return interventions

    def _calculate_urgency(
        self,
        warning_level: str,
        time_to_critical: Optional[int]
    ) -> str:
        """Calculate intervention urgency."""
        if warning_level == "critical":
            return "immediate"
        elif warning_level == "high":
            return "within_15_minutes"
        elif time_to_critical and time_to_critical < 30:
            return "within_30_minutes"
        else:
            return "low"

    def _is_in_low_energy_window(
        self,
        current_hour: float,
        rhythm_profile: RhythmProfile
    ) -> bool:
        """Check if current time is in a low energy window."""
        for window in rhythm_profile.low_energy_windows:
            if '-' in window:
                start_str, end_str = window.split('-')
                start_h = int(start_str.split(':')[0])
                end_h = int(end_str.split(':')[0])

                if start_h <= current_hour < end_h:
                    return True

        return False

    def _create_default_assessment(
        self,
        user_id: str,
        timestamp: datetime
    ) -> RiskAssessment:
        """Create default risk assessment when analysis fails."""
        return RiskAssessment(
            user_id=user_id,
            timestamp=timestamp,
            current_risk_score=0.5,
            risk_type=RiskType.FATIGUE,
            predicted_duration=60,
            confidence=0.3,
            risk_factors={},
            recommendations=["collect_more_sensor_data"]
        )
