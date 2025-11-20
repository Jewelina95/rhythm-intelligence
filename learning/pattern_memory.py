"""
Pattern Memory - 模式记忆
Long-term pattern storage, individual rhythm profiles, and historical trend analysis.
"""
import json
from typing import List, Dict, Optional
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import RhythmProfile, VitalityScore, RiskAssessment


class PatternMemory:
    """
    Stores and retrieves long-term rhythm patterns and user profiles.
    Maintains historical data for trend analysis and pattern recognition.
    """

    def __init__(self, storage_dir: Optional[str] = None):
        """
        Initialize pattern memory system.

        Args:
            storage_dir: Directory for storing pattern data
        """
        self.logger = get_logger('pattern_memory')
        self.logger.info("PatternMemory initialized")

        self.storage_dir = Path(storage_dir) if storage_dir else Path(__file__).parent.parent / 'data' / 'patterns'
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Pattern storage directory: {self.storage_dir}")

    def store_rhythm_pattern(
        self,
        user_id: str,
        rhythm_profile: RhythmProfile
    ) -> Dict[str, any]:
        """
        Store a rhythm pattern in long-term memory.

        Args:
            user_id: User identifier
            rhythm_profile: Rhythm profile to store

        Returns:
            Dictionary with storage confirmation
        """
        self.logger.info(f"Storing rhythm pattern for user {user_id}")

        try:
            # Load existing patterns
            patterns = self._load_user_patterns(user_id)

            # Add new pattern
            pattern_entry = {
                'timestamp': rhythm_profile.timestamp.isoformat(),
                'profile': rhythm_profile.to_dict()
            }

            patterns.append(pattern_entry)

            # Save updated patterns
            self._save_user_patterns(user_id, patterns)

            self.logger.info(f"Rhythm pattern stored, total patterns: {len(patterns)}")

            return {
                'success': True,
                'total_patterns': len(patterns),
                'storage_path': str(self._get_user_pattern_file(user_id))
            }

        except Exception as e:
            self.logger.error(f"Failed to store rhythm pattern for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def store_vitality_score(
        self,
        user_id: str,
        vitality_score: VitalityScore
    ) -> Dict[str, any]:
        """
        Store vitality score in long-term memory.

        Args:
            user_id: User identifier
            vitality_score: Vitality score to store

        Returns:
            Dictionary with storage confirmation
        """
        self.logger.info(f"Storing vitality score for user {user_id}")

        try:
            # Load existing scores
            scores = self._load_user_vitality_scores(user_id)

            # Add new score
            score_entry = {
                'timestamp': vitality_score.timestamp.isoformat(),
                'score': vitality_score.to_dict()
            }

            scores.append(score_entry)

            # Save updated scores
            self._save_user_vitality_scores(user_id, scores)

            self.logger.info(f"Vitality score stored, total scores: {len(scores)}")

            return {
                'success': True,
                'total_scores': len(scores)
            }

        except Exception as e:
            self.logger.error(f"Failed to store vitality score for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def retrieve_rhythm_history(
        self,
        user_id: str,
        days: int = 30
    ) -> List[RhythmProfile]:
        """
        Retrieve rhythm pattern history for a user.

        Args:
            user_id: User identifier
            days: Number of days of history to retrieve

        Returns:
            List of rhythm profiles
        """
        self.logger.info(f"Retrieving {days} days of rhythm history for user {user_id}")

        try:
            patterns = self._load_user_patterns(user_id)

            # Filter by date range
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_patterns = [
                p for p in patterns
                if datetime.fromisoformat(p['timestamp']) >= cutoff_date
            ]

            self.logger.info(f"Retrieved {len(recent_patterns)} rhythm patterns")

            # Convert back to RhythmProfile objects (simplified - using dict for now)
            return recent_patterns

        except Exception as e:
            self.logger.error(f"Failed to retrieve rhythm history for user {user_id}", exception=e)
            return []

    def retrieve_vitality_history(
        self,
        user_id: str,
        days: int = 30
    ) -> List[Dict]:
        """
        Retrieve vitality score history.

        Args:
            user_id: User identifier
            days: Number of days of history

        Returns:
            List of vitality scores
        """
        self.logger.info(f"Retrieving {days} days of vitality history for user {user_id}")

        try:
            scores = self._load_user_vitality_scores(user_id)

            # Filter by date range
            cutoff_date = datetime.now() - timedelta(days=days)
            recent_scores = [
                s for s in scores
                if datetime.fromisoformat(s['timestamp']) >= cutoff_date
            ]

            self.logger.info(f"Retrieved {len(recent_scores)} vitality scores")

            return recent_scores

        except Exception as e:
            self.logger.error(f"Failed to retrieve vitality history for user {user_id}", exception=e)
            return []

    def analyze_historical_trends(
        self,
        user_id: str,
        metric: str = 'vitality',
        days: int = 30
    ) -> Dict[str, any]:
        """
        Analyze historical trends for a specific metric.

        Args:
            user_id: User identifier
            metric: Metric to analyze ('vitality', 'rhythm_stability', etc.)
            days: Number of days to analyze

        Returns:
            Dictionary with trend analysis
        """
        self.logger.info(f"Analyzing historical trends for user {user_id}, metric: {metric}")

        try:
            if metric == 'vitality':
                data = self.retrieve_vitality_history(user_id, days)
                values = [d['score']['overall'] for d in data if 'score' in d]
            elif metric == 'rhythm_stability':
                data = self.retrieve_rhythm_history(user_id, days)
                values = [d['profile']['stability_index'] for d in data if 'profile' in d]
            else:
                self.logger.warning(f"Unknown metric: {metric}")
                return {'success': False, 'reason': 'unknown_metric'}

            if len(values) < 2:
                return {
                    'success': False,
                    'reason': 'insufficient_data',
                    'data_points': len(values)
                }

            # Calculate trends
            import numpy as np

            trend_direction = 'stable'
            if values[-1] > values[0] + 0.1:
                trend_direction = 'improving'
            elif values[-1] < values[0] - 0.1:
                trend_direction = 'declining'

            result = {
                'success': True,
                'metric': metric,
                'data_points': len(values),
                'current_value': values[-1],
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'trend_direction': trend_direction,
                'change_from_start': float(values[-1] - values[0]),
                'volatility': float(np.std(values))
            }

            self.logger.log_data('trend_analysis', result, {'user_id': user_id})

            return result

        except Exception as e:
            self.logger.error(f"Failed to analyze historical trends for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def create_user_profile(
        self,
        user_id: str,
        historical_days: int = 30
    ) -> Dict[str, any]:
        """
        Create comprehensive user profile from historical data.

        Args:
            user_id: User identifier
            historical_days: Days of history to include

        Returns:
            Comprehensive user profile
        """
        self.logger.info(f"Creating user profile for {user_id}")

        try:
            # Retrieve histories
            rhythm_history = self.retrieve_rhythm_history(user_id, historical_days)
            vitality_history = self.retrieve_vitality_history(user_id, historical_days)

            # Calculate profile statistics
            profile = {
                'user_id': user_id,
                'created_at': datetime.now().isoformat(),
                'data_span_days': historical_days,
                'rhythm_data_points': len(rhythm_history),
                'vitality_data_points': len(vitality_history),
                'rhythm_characteristics': self._calculate_rhythm_characteristics(rhythm_history),
                'vitality_characteristics': self._calculate_vitality_characteristics(vitality_history),
                'behavioral_patterns': self._identify_behavioral_patterns(rhythm_history, vitality_history)
            }

            # Save profile
            profile_file = self.storage_dir / f"profile_{user_id}.json"
            with open(profile_file, 'w') as f:
                json.dump(profile, f, indent=2)

            self.logger.info(f"User profile created and saved to {profile_file}")

            return profile

        except Exception as e:
            self.logger.error(f"Failed to create user profile for {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def identify_recurring_patterns(
        self,
        user_id: str,
        pattern_type: str = 'weekly'
    ) -> Dict[str, any]:
        """
        Identify recurring patterns in user data.

        Args:
            user_id: User identifier
            pattern_type: Type of pattern ('daily', 'weekly', 'monthly')

        Returns:
            Dictionary with identified patterns
        """
        self.logger.info(f"Identifying {pattern_type} recurring patterns for user {user_id}")

        try:
            # Load historical data
            if pattern_type == 'weekly':
                days = 28  # 4 weeks
            elif pattern_type == 'monthly':
                days = 90  # 3 months
            else:
                days = 7  # 1 week

            vitality_history = self.retrieve_vitality_history(user_id, days)

            if len(vitality_history) < 7:
                return {
                    'success': False,
                    'reason': 'insufficient_data'
                }

            # Analyze patterns by day of week
            day_patterns = self._analyze_day_of_week_patterns(vitality_history)

            # Analyze time-of-day patterns
            time_patterns = self._analyze_time_of_day_patterns(vitality_history)

            result = {
                'success': True,
                'pattern_type': pattern_type,
                'day_of_week_patterns': day_patterns,
                'time_of_day_patterns': time_patterns,
                'pattern_strength': self._calculate_pattern_strength(day_patterns)
            }

            self.logger.log_data('recurring_patterns', result, {'user_id': user_id})

            return result

        except Exception as e:
            self.logger.error(f"Failed to identify recurring patterns for user {user_id}", exception=e)
            return {'success': False, 'error': str(e)}

    def _load_user_patterns(self, user_id: str) -> List[Dict]:
        """Load user's rhythm patterns from storage."""
        pattern_file = self._get_user_pattern_file(user_id)

        if pattern_file.exists():
            with open(pattern_file, 'r') as f:
                return json.load(f)

        return []

    def _save_user_patterns(self, user_id: str, patterns: List[Dict]):
        """Save user's rhythm patterns to storage."""
        pattern_file = self._get_user_pattern_file(user_id)

        with open(pattern_file, 'w') as f:
            json.dump(patterns, f, indent=2)

    def _get_user_pattern_file(self, user_id: str) -> Path:
        """Get path to user's pattern file."""
        return self.storage_dir / f"rhythm_patterns_{user_id}.json"

    def _load_user_vitality_scores(self, user_id: str) -> List[Dict]:
        """Load user's vitality scores from storage."""
        score_file = self.storage_dir / f"vitality_scores_{user_id}.json"

        if score_file.exists():
            with open(score_file, 'r') as f:
                return json.load(f)

        return []

    def _save_user_vitality_scores(self, user_id: str, scores: List[Dict]):
        """Save user's vitality scores to storage."""
        score_file = self.storage_dir / f"vitality_scores_{user_id}.json"

        with open(score_file, 'w') as f:
            json.dump(scores, f, indent=2)

    def _calculate_rhythm_characteristics(self, rhythm_history: List[Dict]) -> Dict:
        """Calculate rhythm characteristics from history."""
        if not rhythm_history:
            return {}

        import numpy as np

        stability_scores = [r['profile'].get('stability_index', 0.5) for r in rhythm_history if 'profile' in r]
        amplitudes = [r['profile'].get('rhythm_amplitude', 0.5) for r in rhythm_history if 'profile' in r]

        return {
            'average_stability': float(np.mean(stability_scores)) if stability_scores else 0.5,
            'average_amplitude': float(np.mean(amplitudes)) if amplitudes else 0.5,
            'stability_trend': 'stable'  # Simplified
        }

    def _calculate_vitality_characteristics(self, vitality_history: List[Dict]) -> Dict:
        """Calculate vitality characteristics from history."""
        if not vitality_history:
            return {}

        import numpy as np

        overall_scores = [v['score'].get('overall', 0.5) for v in vitality_history if 'score' in v]

        return {
            'average_vitality': float(np.mean(overall_scores)) if overall_scores else 0.5,
            'vitality_range': [float(np.min(overall_scores)), float(np.max(overall_scores))] if overall_scores else [0.0, 1.0],
            'consistency': 1.0 - float(np.std(overall_scores)) if overall_scores else 0.5
        }

    def _identify_behavioral_patterns(
        self,
        rhythm_history: List[Dict],
        vitality_history: List[Dict]
    ) -> Dict:
        """Identify behavioral patterns from combined history."""
        return {
            'consistent_schedule': len(rhythm_history) > 20,
            'vitality_improving': len(vitality_history) > 10,
            'data_collection_frequency': 'high' if len(vitality_history) > 30 else 'moderate'
        }

    def _analyze_day_of_week_patterns(self, vitality_history: List[Dict]) -> Dict:
        """Analyze patterns by day of week."""
        day_scores = defaultdict(list)

        for entry in vitality_history:
            timestamp = datetime.fromisoformat(entry['timestamp'])
            day_name = timestamp.strftime('%A')
            score = entry['score'].get('overall', 0.5)

            day_scores[day_name].append(score)

        # Calculate averages
        import numpy as np

        day_averages = {
            day: float(np.mean(scores))
            for day, scores in day_scores.items()
        }

        return day_averages

    def _analyze_time_of_day_patterns(self, vitality_history: List[Dict]) -> Dict:
        """Analyze patterns by time of day."""
        time_periods = {
            'morning': [],
            'afternoon': [],
            'evening': [],
            'night': []
        }

        for entry in vitality_history:
            timestamp = datetime.fromisoformat(entry['timestamp'])
            hour = timestamp.hour
            score = entry['score'].get('overall', 0.5)

            if 5 <= hour < 12:
                time_periods['morning'].append(score)
            elif 12 <= hour < 17:
                time_periods['afternoon'].append(score)
            elif 17 <= hour < 22:
                time_periods['evening'].append(score)
            else:
                time_periods['night'].append(score)

        # Calculate averages
        import numpy as np

        time_averages = {
            period: float(np.mean(scores)) if scores else 0.5
            for period, scores in time_periods.items()
        }

        return time_averages

    def _calculate_pattern_strength(self, day_patterns: Dict) -> float:
        """Calculate strength of day-of-week pattern."""
        if not day_patterns:
            return 0.0

        import numpy as np

        values = list(day_patterns.values())
        variance = np.var(values)

        # Higher variance = stronger pattern
        strength = min(variance * 5, 1.0)  # Normalize to 0-1

        return float(strength)
