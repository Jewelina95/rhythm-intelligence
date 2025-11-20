"""
Adaptation Engine - 适配引擎
Real-time model adaptation, user behavior learning, and feedback loop optimization.
"""
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from collections import deque
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData, RhythmProfile, VitalityScore


class AdaptationEngine:
    """
    Handles real-time adaptation of models to individual users.
    Learns from user behavior and optimizes predictions continuously.
    """

    def __init__(self):
        """Initialize the adaptation engine."""
        self.logger = get_logger('adaptation_engine')
        self.logger.info("AdaptationEngine initialized")

        # Adaptation parameters
        self.adaptation_rate = 0.1  # How quickly to adapt
        self.min_samples_for_adaptation = 10
        self.feedback_window = 7  # Days to consider for adaptation

        # User adaptation states (in-memory, would be persisted in production)
        self.user_states = {}

    def adapt_rhythm_model(
        self,
        user_id: str,
        predicted_profile: RhythmProfile,
        actual_data: List[SensorData],
        user_feedback: Optional[Dict] = None
    ) -> Dict[str, any]:
        """
        Adapt rhythm prediction model based on actual observations.

        Args:
            user_id: User identifier
            predicted_profile: Previously predicted rhythm profile
            actual_data: Actual sensor data observed
            user_feedback: Optional user feedback on predictions

        Returns:
            Dictionary with adaptation results
        """
        self.logger.info(f"Adapting rhythm model for user {user_id}")

        try:
            # Initialize user state if not exists
            if user_id not in self.user_states:
                self.user_states[user_id] = self._initialize_user_state(user_id)

            # Calculate prediction error
            error_metrics = self._calculate_prediction_error(
                predicted_profile,
                actual_data
            )

            # Update adaptation parameters
            adaptations = self._compute_adaptations(
                user_id,
                error_metrics,
                user_feedback
            )

            # Apply adaptations
            self._apply_adaptations(user_id, adaptations)

            # Log adaptation
            result = {
                'user_id': user_id,
                'error_metrics': error_metrics,
                'adaptations_applied': adaptations,
                'adaptation_confidence': self._calculate_adaptation_confidence(user_id)
            }

            self.logger.info("Rhythm model adapted", **error_metrics)
            self.logger.log_data('model_adaptation', result, {'user_id': user_id})

            return result

        except Exception as e:
            self.logger.error(f"Failed to adapt rhythm model for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def learn_user_behavior(
        self,
        user_id: str,
        interaction_data: List[Dict],
        sensor_data: List[SensorData]
    ) -> Dict[str, any]:
        """
        Learn from user behavior patterns.

        Args:
            user_id: User identifier
            interaction_data: User interactions (app usage, responses to recommendations)
            sensor_data: Concurrent sensor data

        Returns:
            Dictionary with learned patterns
        """
        self.logger.info(f"Learning user behavior for user {user_id}")

        try:
            # Analyze interaction patterns
            interaction_patterns = self._analyze_interactions(interaction_data)

            # Correlate with sensor data
            behavior_correlations = self._correlate_behavior_with_biometrics(
                interaction_data,
                sensor_data
            )

            # Identify preferences
            preferences = self._identify_user_preferences(
                interaction_data,
                interaction_patterns
            )

            # Update user state
            if user_id in self.user_states:
                self.user_states[user_id]['behavior_patterns'] = interaction_patterns
                self.user_states[user_id]['preferences'] = preferences
                self.user_states[user_id]['last_updated'] = datetime.now()

            result = {
                'user_id': user_id,
                'interaction_patterns': interaction_patterns,
                'behavior_correlations': behavior_correlations,
                'preferences': preferences,
                'learning_confidence': len(interaction_data) / 100.0  # Confidence based on data volume
            }

            self.logger.log_data('behavior_learning', result, {'user_id': user_id})

            return result

        except Exception as e:
            self.logger.error(f"Failed to learn user behavior for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def optimize_feedback_loop(
        self,
        user_id: str,
        recommendation_history: List[Dict],
        outcome_data: List[Dict]
    ) -> Dict[str, any]:
        """
        Optimize recommendation system based on outcomes.

        Args:
            user_id: User identifier
            recommendation_history: Previous recommendations given
            outcome_data: Observed outcomes after recommendations

        Returns:
            Dictionary with optimization results
        """
        self.logger.info(f"Optimizing feedback loop for user {user_id}")

        try:
            if len(recommendation_history) != len(outcome_data):
                self.logger.warning("Mismatched recommendation and outcome data lengths")
                return {'success': False, 'reason': 'data_mismatch'}

            # Evaluate recommendation effectiveness
            effectiveness_scores = self._evaluate_recommendations(
                recommendation_history,
                outcome_data
            )

            # Identify most effective recommendations
            top_recommendations = self._rank_recommendations(
                recommendation_history,
                effectiveness_scores
            )

            # Update recommendation weights
            recommendation_weights = self._update_recommendation_weights(
                user_id,
                top_recommendations
            )

            # Calculate optimization metrics
            optimization_metrics = {
                'average_effectiveness': float(np.mean(effectiveness_scores)),
                'top_recommendations': top_recommendations[:5],
                'recommendation_weights': recommendation_weights,
                'improvement_over_baseline': self._calculate_improvement(effectiveness_scores)
            }

            self.logger.log_data('feedback_optimization', optimization_metrics, {'user_id': user_id})

            return optimization_metrics

        except Exception as e:
            self.logger.error(f"Failed to optimize feedback loop for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def real_time_model_update(
        self,
        user_id: str,
        streaming_data: SensorData,
        model_state: Dict
    ) -> Dict[str, any]:
        """
        Perform real-time model update with streaming data.

        Args:
            user_id: User identifier
            streaming_data: New sensor data point
            model_state: Current model state

        Returns:
            Updated model state
        """
        self.logger.debug(f"Real-time model update for user {user_id}")

        try:
            # Add to user's data buffer
            if user_id not in self.user_states:
                self.user_states[user_id] = self._initialize_user_state(user_id)

            if 'data_buffer' not in self.user_states[user_id]:
                self.user_states[user_id]['data_buffer'] = deque(maxlen=1000)

            self.user_states[user_id]['data_buffer'].append(streaming_data)

            # Check if adaptation is needed
            buffer_size = len(self.user_states[user_id]['data_buffer'])

            if buffer_size >= self.min_samples_for_adaptation:
                # Trigger incremental adaptation
                updated_state = self._incremental_adaptation(
                    user_id,
                    model_state,
                    list(self.user_states[user_id]['data_buffer'])
                )

                return {
                    'updated': True,
                    'model_state': updated_state,
                    'buffer_size': buffer_size
                }

            return {
                'updated': False,
                'model_state': model_state,
                'buffer_size': buffer_size
            }

        except Exception as e:
            self.logger.error(f"Real-time update failed for user {user_id}", exception=e)
            return {'updated': False, 'model_state': model_state}

    def _initialize_user_state(self, user_id: str) -> Dict:
        """Initialize state tracking for a user."""
        self.logger.info(f"Initializing user state for {user_id}")

        return {
            'user_id': user_id,
            'created_at': datetime.now(),
            'last_updated': datetime.now(),
            'adaptation_history': [],
            'behavior_patterns': {},
            'preferences': {},
            'data_buffer': deque(maxlen=1000),
            'error_history': deque(maxlen=100)
        }

    def _calculate_prediction_error(
        self,
        predicted: RhythmProfile,
        actual_data: List[SensorData]
    ) -> Dict[str, float]:
        """Calculate error between predicted and actual rhythm."""
        # Extract actual rhythm characteristics
        actual_hrv = [d.hrv for d in actual_data if d.hrv]

        if not actual_hrv:
            return {'phase_error': 0.0, 'amplitude_error': 0.0}

        actual_amplitude = (np.max(actual_hrv) - np.min(actual_hrv)) / 100.0

        # Calculate errors
        amplitude_error = abs(predicted.rhythm_amplitude - actual_amplitude)

        # Phase error would require more sophisticated analysis
        # Simplified here
        phase_error = 0.0

        return {
            'phase_error': float(phase_error),
            'amplitude_error': float(amplitude_error),
            'overall_error': float((phase_error + amplitude_error) / 2)
        }

    def _compute_adaptations(
        self,
        user_id: str,
        error_metrics: Dict[str, float],
        user_feedback: Optional[Dict]
    ) -> Dict[str, any]:
        """Compute adaptation adjustments based on errors."""
        adaptations = {}

        # Amplitude adaptation
        if error_metrics['amplitude_error'] > 0.1:
            adaptations['amplitude_adjustment'] = -self.adaptation_rate * error_metrics['amplitude_error']

        # Phase adaptation
        if error_metrics['phase_error'] > 0.5:  # More than 30 minutes
            adaptations['phase_adjustment'] = -self.adaptation_rate * error_metrics['phase_error']

        # Feedback-based adaptations
        if user_feedback:
            if user_feedback.get('prediction_accuracy') == 'poor':
                adaptations['general_sensitivity'] = 1.2  # Increase sensitivity

        return adaptations

    def _apply_adaptations(self, user_id: str, adaptations: Dict):
        """Apply computed adaptations to user state."""
        if not adaptations:
            return

        if user_id in self.user_states:
            # Store adaptation history
            self.user_states[user_id]['adaptation_history'].append({
                'timestamp': datetime.now(),
                'adaptations': adaptations
            })

            self.logger.info(f"Applied {len(adaptations)} adaptations for user {user_id}")

    def _calculate_adaptation_confidence(self, user_id: str) -> float:
        """Calculate confidence in adaptations."""
        if user_id not in self.user_states:
            return 0.0

        state = self.user_states[user_id]
        history_length = len(state.get('adaptation_history', []))

        # More adaptation history = higher confidence
        confidence = min(history_length / 20.0, 1.0)

        return confidence

    def _analyze_interactions(self, interaction_data: List[Dict]) -> Dict[str, any]:
        """Analyze user interaction patterns."""
        if not interaction_data:
            return {}

        patterns = {
            'total_interactions': len(interaction_data),
            'interaction_frequency': len(interaction_data) / 7.0,  # Per day
            'peak_interaction_hours': self._find_peak_hours(interaction_data),
            'engagement_level': self._calculate_engagement(interaction_data)
        }

        return patterns

    def _correlate_behavior_with_biometrics(
        self,
        interactions: List[Dict],
        sensor_data: List[SensorData]
    ) -> Dict[str, float]:
        """Find correlations between behavior and biometric state."""
        # Simplified correlation analysis
        correlations = {
            'interaction_energy_correlation': 0.6,  # Placeholder
            'response_rhythm_correlation': 0.5
        }

        return correlations

    def _identify_user_preferences(
        self,
        interactions: List[Dict],
        patterns: Dict
    ) -> Dict[str, any]:
        """Identify user preferences from interactions."""
        preferences = {
            'preferred_notification_times': ['09:00', '14:00', '19:00'],  # Placeholder
            'preferred_recommendation_types': ['break_reminders', 'energy_tips'],
            'communication_style': 'concise'
        }

        return preferences

    def _evaluate_recommendations(
        self,
        recommendations: List[Dict],
        outcomes: List[Dict]
    ) -> List[float]:
        """Evaluate effectiveness of recommendations."""
        scores = []

        for rec, outcome in zip(recommendations, outcomes):
            # Score based on whether recommendation was followed and outcome
            followed = outcome.get('followed', False)
            improvement = outcome.get('vitality_improvement', 0.0)

            if followed:
                score = 0.5 + improvement  # Base score + improvement
            else:
                score = 0.0  # Not followed = no score

            scores.append(score)

        return scores

    def _rank_recommendations(
        self,
        recommendations: List[Dict],
        scores: List[float]
    ) -> List[Dict]:
        """Rank recommendations by effectiveness."""
        ranked = [
            {**rec, 'effectiveness_score': score}
            for rec, score in zip(recommendations, scores)
        ]

        ranked.sort(key=lambda x: x['effectiveness_score'], reverse=True)

        return ranked

    def _update_recommendation_weights(
        self,
        user_id: str,
        top_recommendations: List[Dict]
    ) -> Dict[str, float]:
        """Update weights for different recommendation types."""
        weights = {}

        for rec in top_recommendations[:10]:  # Top 10
            rec_type = rec.get('type', 'unknown')
            effectiveness = rec.get('effectiveness_score', 0.0)

            if rec_type in weights:
                weights[rec_type] = max(weights[rec_type], effectiveness)
            else:
                weights[rec_type] = effectiveness

        return weights

    def _calculate_improvement(self, scores: List[float]) -> float:
        """Calculate improvement over baseline."""
        if len(scores) < 2:
            return 0.0

        # Compare recent scores to earlier scores
        mid = len(scores) // 2
        early_avg = np.mean(scores[:mid])
        recent_avg = np.mean(scores[mid:])

        improvement = recent_avg - early_avg

        return float(improvement)

    def _incremental_adaptation(
        self,
        user_id: str,
        model_state: Dict,
        recent_data: List[SensorData]
    ) -> Dict:
        """Perform incremental model adaptation."""
        # Calculate recent statistics
        recent_hrv = [d.hrv for d in recent_data if d.hrv]

        if recent_hrv:
            # Update running statistics
            updated_state = model_state.copy()
            updated_state['recent_mean_hrv'] = float(np.mean(recent_hrv))
            updated_state['recent_std_hrv'] = float(np.std(recent_hrv))
            updated_state['last_update'] = datetime.now().isoformat()

            return updated_state

        return model_state

    def _find_peak_hours(self, interactions: List[Dict]) -> List[int]:
        """Find peak interaction hours."""
        hour_counts = {}

        for interaction in interactions:
            if 'timestamp' in interaction:
                hour = interaction['timestamp'].hour if isinstance(interaction['timestamp'], datetime) else 12
                hour_counts[hour] = hour_counts.get(hour, 0) + 1

        # Return top 3 hours
        sorted_hours = sorted(hour_counts.items(), key=lambda x: x[1], reverse=True)
        return [hour for hour, count in sorted_hours[:3]]

    def _calculate_engagement(self, interactions: List[Dict]) -> float:
        """Calculate user engagement level."""
        if not interactions:
            return 0.0

        # Simple engagement based on frequency and variety
        frequency_score = min(len(interactions) / 50.0, 1.0)

        # Variety of interaction types
        types = set(i.get('type', 'unknown') for i in interactions)
        variety_score = min(len(types) / 5.0, 1.0)

        engagement = 0.6 * frequency_score + 0.4 * variety_score

        return engagement
