"""
Vitality Scorer Agent - 精力评分智能体
Synthesizes rhythm stability, recovery quality, stress load, and circadian sync into comprehensive vitality scores.

Agent Prompt:
"You are a holistic vitality assessment expert. Your mission:
- Synthesize rhythm stability, recovery quality, stress load, and circadian sync
- Calculate comprehensive VitalityScore (0-1) with component breakdown
- Track vitality trends and identify improvement opportunities
- Provide quantified feedback on energy management effectiveness
- Output: Actionable vitality metrics and personalized insights
Objective: Translate complex biometric data into clear vitality understanding."
"""
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import (
    SensorData, VitalityScore, VitalityComponents,
    RhythmProfile, RiskAssessment, TrendDirection
)


class VitalityScorerAgent:
    """
    AI Agent for comprehensive vitality scoring.
    Integrates multiple health dimensions into actionable vitality metrics.
    """

    SYSTEM_PROMPT = """You are a holistic vitality assessment expert. Your mission:
- Synthesize rhythm stability, recovery quality, stress load, and circadian sync
- Calculate comprehensive VitalityScore (0-1) with component breakdown
- Track vitality trends and identify improvement opportunities
- Provide quantified feedback on energy management effectiveness
- Output: Actionable vitality metrics and personalized insights
Objective: Translate complex biometric data into clear vitality understanding."""

    def __init__(self):
        """Initialize the Vitality Scorer Agent."""
        self.logger = get_logger('vitality_scorer_agent')
        self.logger.info("VitalityScorerAgent initialized with system prompt")

        # Component weights for overall score
        self.weights = {
            'rhythm': 0.30,
            'recovery': 0.30,
            'stress': 0.25,
            'sync': 0.15
        }

    def calculate_vitality_score(
        self,
        user_id: str,
        rhythm_profile: RhythmProfile,
        recent_sensor_data: List[SensorData],
        risk_assessment: Optional[RiskAssessment] = None,
        historical_scores: Optional[List[float]] = None
    ) -> VitalityScore:
        """
        Calculate comprehensive vitality score.

        Args:
            user_id: User identifier
            rhythm_profile: User's rhythm profile
            recent_sensor_data: Recent sensor data (24-48 hours)
            risk_assessment: Current risk assessment (optional)
            historical_scores: Historical vitality scores for trend analysis

        Returns:
            VitalityScore with complete assessment
        """
        self.logger.info(f"Calculating vitality score for user {user_id}")
        self.logger.log_function_call('calculate_vitality_score', args=(user_id,))

        try:
            # 1. Calculate individual components
            rhythm_score = self._assess_rhythm_stability(rhythm_profile)
            recovery_score = self._assess_recovery_quality(recent_sensor_data)
            stress_score = self._assess_stress_load(recent_sensor_data, risk_assessment)
            sync_score = rhythm_profile.sync_score

            # Create components object
            components = VitalityComponents(
                rhythm=rhythm_score,
                recovery=recovery_score,
                stress=stress_score,
                sync=sync_score
            )

            # 2. Calculate weighted overall score
            overall_score = self._calculate_weighted_score(components)

            # 3. Determine trend
            trend = self._determine_trend(overall_score, historical_scores)

            # 4. Generate recommendations
            recommendations = self._generate_vitality_recommendations(
                components,
                overall_score,
                trend
            )

            # 5. Generate insights
            insights = self._generate_vitality_insights(
                components,
                overall_score,
                trend,
                rhythm_profile
            )

            # Create vitality score object
            vitality_score = VitalityScore(
                user_id=user_id,
                timestamp=datetime.now(),
                overall=overall_score,
                components=components,
                trend=trend,
                recommendations=recommendations,
                insights=insights
            )

            # Log the score
            self.logger.info(f"Vitality score calculated: {overall_score:.2f}, trend: {trend.value}")
            self.logger.log_vitality_score(user_id, vitality_score.to_dict())

            return vitality_score

        except Exception as e:
            self.logger.error(f"Failed to calculate vitality score for user {user_id}", exception=e)
            return self._create_default_vitality_score(user_id)

    def track_vitality_trends(
        self,
        user_id: str,
        historical_scores: List[VitalityScore],
        window_days: int = 7
    ) -> Dict[str, any]:
        """
        Track vitality trends over time.

        Args:
            user_id: User identifier
            historical_scores: Historical vitality scores
            window_days: Number of days to analyze

        Returns:
            Dictionary with trend analysis
        """
        self.logger.info(f"Tracking vitality trends for user {user_id}")

        try:
            if len(historical_scores) < 3:
                self.logger.warning("Insufficient historical data for trend tracking")
                return self._default_trend_analysis()

            # Extract overall scores and timestamps
            scores = [score.overall for score in historical_scores]
            timestamps = [score.timestamp for score in historical_scores]

            # Calculate trend statistics
            trend_slope = self._calculate_trend_slope(scores)
            volatility = self._calculate_volatility(scores)

            # Identify patterns
            improving_periods = self._identify_improving_periods(historical_scores)
            declining_periods = self._identify_declining_periods(historical_scores)

            # Component trends
            component_trends = self._analyze_component_trends(historical_scores)

            # Generate trend insights
            trend_insights = self._generate_trend_insights(
                trend_slope,
                volatility,
                component_trends
            )

            result = {
                'user_id': user_id,
                'trend_slope': trend_slope,
                'volatility': volatility,
                'overall_trend': self._classify_overall_trend(trend_slope),
                'improving_periods': improving_periods,
                'declining_periods': declining_periods,
                'component_trends': component_trends,
                'insights': trend_insights,
                'stability': self._calculate_trend_stability(volatility)
            }

            self.logger.log_data('vitality_trends', result, {'user_id': user_id})
            return result

        except Exception as e:
            self.logger.error("Failed to track vitality trends", exception=e)
            return self._default_trend_analysis()

    def identify_improvement_opportunities(
        self,
        user_id: str,
        current_score: VitalityScore,
        rhythm_profile: RhythmProfile,
        sensor_data: List[SensorData]
    ) -> Dict[str, any]:
        """
        Identify specific opportunities for vitality improvement.

        Args:
            user_id: User identifier
            current_score: Current vitality score
            rhythm_profile: User's rhythm profile
            sensor_data: Recent sensor data

        Returns:
            Dictionary with improvement opportunities
        """
        self.logger.info(f"Identifying improvement opportunities for user {user_id}")

        try:
            opportunities = []

            # Analyze each component for improvement potential
            components = current_score.components

            # Rhythm improvement
            if components.rhythm < 0.7:
                rhythm_improvements = self._identify_rhythm_improvements(rhythm_profile)
                opportunities.extend(rhythm_improvements)

            # Recovery improvement
            if components.recovery < 0.7:
                recovery_improvements = self._identify_recovery_improvements(sensor_data)
                opportunities.extend(recovery_improvements)

            # Stress management
            if components.stress < 0.6:
                stress_improvements = self._identify_stress_improvements(sensor_data)
                opportunities.extend(stress_improvements)

            # Sync improvement
            if components.sync < 0.7:
                sync_improvements = self._identify_sync_improvements(rhythm_profile)
                opportunities.extend(sync_improvements)

            # Prioritize opportunities
            prioritized = self._prioritize_opportunities(opportunities, components)

            result = {
                'user_id': user_id,
                'opportunities': prioritized,
                'estimated_impact': self._estimate_improvement_impact(prioritized),
                'quick_wins': [opp for opp in prioritized if opp.get('effort', 'medium') == 'low'][:3],
                'long_term_strategies': [opp for opp in prioritized if opp.get('timeframe') == 'long_term'][:3]
            }

            self.logger.log_data('improvement_opportunities', result, {'user_id': user_id})
            return result

        except Exception as e:
            self.logger.error("Failed to identify improvement opportunities", exception=e)
            return {'opportunities': [], 'quick_wins': [], 'long_term_strategies': []}

    def _assess_rhythm_stability(self, rhythm_profile: RhythmProfile) -> float:
        """Assess rhythm component of vitality."""
        # Combine stability index and amplitude
        score = (
            0.6 * rhythm_profile.stability_index +
            0.4 * rhythm_profile.rhythm_amplitude
        )

        self.logger.debug(f"Rhythm stability score: {score:.2f}")
        return score

    def _assess_recovery_quality(self, sensor_data: List[SensorData]) -> float:
        """Assess recovery component of vitality."""
        if len(sensor_data) < 24:
            return 0.5

        # Identify rest/sleep periods
        rest_quality_scores = []

        for i, data in enumerate(sensor_data):
            hour = data.timestamp.hour

            # Focus on typical sleep hours
            if 22 <= hour or hour <= 6:
                if data.activity_level is not None and data.activity_level < 0.2:
                    # Good rest indicated by low activity and good HRV
                    if data.hrv:
                        rest_quality = min(data.hrv / 80.0, 1.0)  # Normalize HRV
                        rest_quality_scores.append(rest_quality)

        recovery_score = np.mean(rest_quality_scores) if rest_quality_scores else 0.5

        self.logger.debug(f"Recovery quality score: {recovery_score:.2f}")
        return recovery_score

    def _assess_stress_load(
        self,
        sensor_data: List[SensorData],
        risk_assessment: Optional[RiskAssessment]
    ) -> float:
        """Assess stress load (inverse - lower stress = higher score)."""
        stress_indicators = []

        # HRV-based stress
        hrv_values = [d.hrv for d in sensor_data if d.hrv]
        if hrv_values:
            avg_hrv = np.mean(hrv_values)
            hrv_stress = 1.0 - min(avg_hrv / 80.0, 1.0)  # Higher HRV = lower stress
            stress_indicators.append(hrv_stress)

        # Activity-based stress (prolonged high activity)
        activity_values = [d.activity_level for d in sensor_data if d.activity_level is not None]
        if activity_values:
            high_activity_ratio = sum(1 for a in activity_values if a > 0.7) / len(activity_values)
            activity_stress = high_activity_ratio
            stress_indicators.append(activity_stress)

        # Risk-based stress
        if risk_assessment:
            risk_stress = risk_assessment.current_risk_score
            stress_indicators.append(risk_stress)

        # Combine (invert so higher = better)
        avg_stress = np.mean(stress_indicators) if stress_indicators else 0.5
        stress_score = 1.0 - avg_stress

        self.logger.debug(f"Stress load score: {stress_score:.2f}")
        return stress_score

    def _calculate_weighted_score(self, components: VitalityComponents) -> float:
        """Calculate weighted overall vitality score."""
        overall = (
            self.weights['rhythm'] * components.rhythm +
            self.weights['recovery'] * components.recovery +
            self.weights['stress'] * components.stress +
            self.weights['sync'] * components.sync
        )

        return round(overall, 2)

    def _determine_trend(
        self,
        current_score: float,
        historical_scores: Optional[List[float]]
    ) -> TrendDirection:
        """Determine vitality trend."""
        if not historical_scores or len(historical_scores) < 2:
            return TrendDirection.STABLE

        recent_avg = np.mean(historical_scores[-3:]) if len(historical_scores) >= 3 else historical_scores[-1]

        if current_score > recent_avg + 0.05:
            return TrendDirection.IMPROVING
        elif current_score < recent_avg - 0.05:
            return TrendDirection.DECLINING
        else:
            return TrendDirection.STABLE

    def _generate_vitality_recommendations(
        self,
        components: VitalityComponents,
        overall_score: float,
        trend: TrendDirection
    ) -> List[str]:
        """Generate personalized vitality recommendations."""
        recommendations = []

        # Overall score recommendations
        if overall_score < 0.5:
            recommendations.append("prioritize_rest_and_recovery")

        # Component-specific recommendations
        if components.rhythm < 0.6:
            recommendations.append("establish_consistent_daily_schedule")

        if components.recovery < 0.6:
            recommendations.append("improve_sleep_quality")

        if components.stress < 0.6:
            recommendations.append("implement_stress_management_techniques")

        if components.sync < 0.6:
            recommendations.append("optimize_light_exposure_timing")

        # Trend-based recommendations
        if trend == TrendDirection.DECLINING:
            recommendations.append("review_recent_lifestyle_changes")

        return recommendations

    def _generate_vitality_insights(
        self,
        components: VitalityComponents,
        overall_score: float,
        trend: TrendDirection,
        rhythm_profile: RhythmProfile
    ) -> str:
        """Generate human-readable vitality insights."""
        insights = []

        # Overall assessment
        if overall_score > 0.8:
            insights.append("Excellent vitality levels")
        elif overall_score > 0.6:
            insights.append("Good vitality with room for optimization")
        elif overall_score > 0.4:
            insights.append("Moderate vitality - focus on key improvements")
        else:
            insights.append("Low vitality - immediate attention recommended")

        # Strongest component
        component_scores = {
            'Rhythm stability': components.rhythm,
            'Recovery quality': components.recovery,
            'Stress management': components.stress,
            'Circadian sync': components.sync
        }
        strongest = max(component_scores.items(), key=lambda x: x[1])
        insights.append(f"Strongest area: {strongest[0]}")

        # Weakest component
        weakest = min(component_scores.items(), key=lambda x: x[1])
        if weakest[1] < 0.6:
            insights.append(f"Focus improvement on: {weakest[0]}")

        # Trend insight
        if trend == TrendDirection.IMPROVING:
            insights.append("Positive trend - continue current practices")
        elif trend == TrendDirection.DECLINING:
            insights.append("Declining trend - assess recent changes")

        return " | ".join(insights)

    def _calculate_trend_slope(self, scores: List[float]) -> float:
        """Calculate trend slope using linear regression."""
        x = np.arange(len(scores))
        slope = np.polyfit(x, scores, 1)[0]
        return float(slope)

    def _calculate_volatility(self, scores: List[float]) -> float:
        """Calculate score volatility (standard deviation)."""
        return float(np.std(scores))

    def _identify_improving_periods(
        self,
        historical_scores: List[VitalityScore]
    ) -> List[Dict]:
        """Identify periods of improvement."""
        improving_periods = []

        for i in range(1, len(historical_scores)):
            if historical_scores[i].overall > historical_scores[i-1].overall + 0.1:
                improving_periods.append({
                    'start': historical_scores[i-1].timestamp.strftime("%Y-%m-%d"),
                    'end': historical_scores[i].timestamp.strftime("%Y-%m-%d"),
                    'improvement': float(historical_scores[i].overall - historical_scores[i-1].overall)
                })

        return improving_periods

    def _identify_declining_periods(
        self,
        historical_scores: List[VitalityScore]
    ) -> List[Dict]:
        """Identify periods of decline."""
        declining_periods = []

        for i in range(1, len(historical_scores)):
            if historical_scores[i].overall < historical_scores[i-1].overall - 0.1:
                declining_periods.append({
                    'start': historical_scores[i-1].timestamp.strftime("%Y-%m-%d"),
                    'end': historical_scores[i].timestamp.strftime("%Y-%m-%d"),
                    'decline': float(historical_scores[i-1].overall - historical_scores[i].overall)
                })

        return declining_periods

    def _analyze_component_trends(
        self,
        historical_scores: List[VitalityScore]
    ) -> Dict[str, str]:
        """Analyze trends in individual components."""
        components_over_time = defaultdict(list)

        for score in historical_scores:
            components_over_time['rhythm'].append(score.components.rhythm)
            components_over_time['recovery'].append(score.components.recovery)
            components_over_time['stress'].append(score.components.stress)
            components_over_time['sync'].append(score.components.sync)

        trends = {}
        for component, values in components_over_time.items():
            if len(values) >= 2:
                slope = self._calculate_trend_slope(values)
                trends[component] = self._classify_slope(slope)

        return trends

    def _classify_slope(self, slope: float) -> str:
        """Classify trend slope."""
        if slope > 0.01:
            return "improving"
        elif slope < -0.01:
            return "declining"
        else:
            return "stable"

    def _generate_trend_insights(
        self,
        trend_slope: float,
        volatility: float,
        component_trends: Dict[str, str]
    ) -> str:
        """Generate insights from trend analysis."""
        insights = []

        # Overall trend
        if abs(trend_slope) < 0.01:
            insights.append("Stable vitality over time")
        elif trend_slope > 0.02:
            insights.append("Significant improvement trajectory")
        elif trend_slope < -0.02:
            insights.append("Declining trajectory - intervention needed")

        # Volatility
        if volatility > 0.15:
            insights.append("High variability - focus on consistency")
        elif volatility < 0.05:
            insights.append("Excellent stability")

        # Component highlights
        improving_components = [k for k, v in component_trends.items() if v == "improving"]
        if improving_components:
            insights.append(f"Improving: {', '.join(improving_components)}")

        return " | ".join(insights)

    def _classify_overall_trend(self, slope: float) -> str:
        """Classify overall trend direction."""
        if slope > 0.02:
            return "strongly_improving"
        elif slope > 0.005:
            return "improving"
        elif slope > -0.005:
            return "stable"
        elif slope > -0.02:
            return "declining"
        else:
            return "strongly_declining"

    def _calculate_trend_stability(self, volatility: float) -> str:
        """Calculate trend stability classification."""
        if volatility < 0.05:
            return "very_stable"
        elif volatility < 0.1:
            return "stable"
        elif volatility < 0.15:
            return "moderate"
        else:
            return "volatile"

    def _identify_rhythm_improvements(self, rhythm_profile: RhythmProfile) -> List[Dict]:
        """Identify rhythm improvement opportunities."""
        improvements = []

        if rhythm_profile.stability_index < 0.7:
            improvements.append({
                'area': 'rhythm_stability',
                'action': 'maintain_consistent_sleep_wake_times',
                'impact': 'high',
                'effort': 'medium',
                'timeframe': 'medium_term'
            })

        if abs(rhythm_profile.phase_shift) > 1.5:
            improvements.append({
                'area': 'phase_alignment',
                'action': 'gradual_schedule_adjustment',
                'impact': 'high',
                'effort': 'medium',
                'timeframe': 'long_term'
            })

        return improvements

    def _identify_recovery_improvements(self, sensor_data: List[SensorData]) -> List[Dict]:
        """Identify recovery improvement opportunities."""
        improvements = []

        # Check sleep duration
        low_activity_hours = sum(1 for d in sensor_data if d.activity_level and d.activity_level < 0.2)
        if low_activity_hours < 7:
            improvements.append({
                'area': 'sleep_duration',
                'action': 'increase_sleep_time_to_7_8_hours',
                'impact': 'high',
                'effort': 'medium',
                'timeframe': 'short_term'
            })

        return improvements

    def _identify_stress_improvements(self, sensor_data: List[SensorData]) -> List[Dict]:
        """Identify stress management improvements."""
        improvements = []

        hrv_values = [d.hrv for d in sensor_data if d.hrv]
        if hrv_values and np.mean(hrv_values) < 50:
            improvements.append({
                'area': 'stress_management',
                'action': 'implement_relaxation_techniques',
                'impact': 'high',
                'effort': 'low',
                'timeframe': 'short_term'
            })

        return improvements

    def _identify_sync_improvements(self, rhythm_profile: RhythmProfile) -> List[Dict]:
        """Identify synchronization improvement opportunities."""
        improvements = []

        if rhythm_profile.sync_score < 0.6:
            improvements.append({
                'area': 'light_synchronization',
                'action': 'optimize_morning_light_exposure',
                'impact': 'medium',
                'effort': 'low',
                'timeframe': 'short_term'
            })

        return improvements

    def _prioritize_opportunities(
        self,
        opportunities: List[Dict],
        components: VitalityComponents
    ) -> List[Dict]:
        """Prioritize improvement opportunities."""
        # Sort by impact (high first) and effort (low first)
        impact_order = {'high': 3, 'medium': 2, 'low': 1}
        effort_order = {'low': 3, 'medium': 2, 'high': 1}

        sorted_opps = sorted(
            opportunities,
            key=lambda x: (impact_order.get(x.get('impact', 'medium'), 2),
                          effort_order.get(x.get('effort', 'medium'), 2)),
            reverse=True
        )

        return sorted_opps

    def _estimate_improvement_impact(self, opportunities: List[Dict]) -> float:
        """Estimate total improvement impact if opportunities are addressed."""
        if not opportunities:
            return 0.0

        impact_values = {'high': 0.15, 'medium': 0.10, 'low': 0.05}

        total_impact = sum(impact_values.get(opp.get('impact', 'medium'), 0.1) for opp in opportunities[:5])
        return min(total_impact, 0.5)  # Cap at 0.5 improvement

    def _default_trend_analysis(self) -> Dict[str, any]:
        """Return default trend analysis."""
        return {
            'trend_slope': 0.0,
            'volatility': 0.0,
            'overall_trend': 'unknown',
            'improving_periods': [],
            'declining_periods': [],
            'component_trends': {},
            'insights': 'Insufficient data for trend analysis',
            'stability': 'unknown'
        }

    def _create_default_vitality_score(self, user_id: str) -> VitalityScore:
        """Create default vitality score when calculation fails."""
        components = VitalityComponents(
            rhythm=0.5,
            recovery=0.5,
            stress=0.5,
            sync=0.5
        )

        return VitalityScore(
            user_id=user_id,
            timestamp=datetime.now(),
            overall=0.5,
            components=components,
            trend=TrendDirection.STABLE,
            recommendations=["collect_more_sensor_data"],
            insights="Insufficient data for comprehensive assessment"
        )
