"""
Data structures for DayPilot Rhythm Intelligence.
Defines the core data models used throughout the system.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any
from datetime import datetime
from enum import Enum


class RiskType(Enum):
    """Types of cognitive risks."""
    FATIGUE = "fatigue"
    MISALIGNMENT = "misalignment"
    AFTERNOON_DIP = "afternoon_dip"
    COLLAPSE_RISK = "collapse_risk"
    RECOVERY_DEFICIT = "recovery_deficit"


class TrendDirection(Enum):
    """Trend directions for vitality scores."""
    IMPROVING = "improving"
    STABLE = "stable"
    DECLINING = "declining"


@dataclass
class SensorData:
    """Raw sensor data input."""
    timestamp: datetime
    heart_rate: Optional[float] = None
    hrv: Optional[float] = None  # Heart rate variability
    activity_level: Optional[float] = None
    sleep_stage: Optional[str] = None
    light_exposure: Optional[float] = None  # Lux
    skin_temperature: Optional[float] = None
    accelerometer: Optional[Dict[str, float]] = None
    location: Optional[str] = None
    user_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp.isoformat(),
            'heart_rate': self.heart_rate,
            'hrv': self.hrv,
            'activity_level': self.activity_level,
            'sleep_stage': self.sleep_stage,
            'light_exposure': self.light_exposure,
            'skin_temperature': self.skin_temperature,
            'accelerometer': self.accelerometer,
            'location': self.location,
            'user_id': self.user_id
        }


@dataclass
class RhythmProfile:
    """24-hour energy rhythm profile."""
    user_id: str
    timestamp: datetime
    circadian_phase: float  # Hours (0-24)
    rhythm_amplitude: float  # 0-1
    stability_index: float  # 0-1
    peak_times: List[str]  # HH:MM format
    low_energy_windows: List[str]  # "HH:MM-HH:MM" format
    phase_shift: float = 0.0  # Hours shifted from baseline
    sync_score: float = 0.0  # 0-1, circadian alignment

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'circadian_phase': self.circadian_phase,
            'rhythm_amplitude': self.rhythm_amplitude,
            'stability_index': self.stability_index,
            'peak_times': self.peak_times,
            'low_energy_windows': self.low_energy_windows,
            'phase_shift': self.phase_shift,
            'sync_score': self.sync_score
        }


@dataclass
class RiskAssessment:
    """Cognitive risk assessment result."""
    user_id: str
    timestamp: datetime
    current_risk_score: float  # 0-1
    risk_type: RiskType
    predicted_duration: int  # minutes
    confidence: float  # 0-1
    risk_factors: Dict[str, float] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'current_risk_score': self.current_risk_score,
            'risk_type': self.risk_type.value,
            'predicted_duration': self.predicted_duration,
            'confidence': self.confidence,
            'risk_factors': self.risk_factors,
            'recommendations': self.recommendations
        }


@dataclass
class VitalityComponents:
    """Components of vitality score."""
    rhythm: float  # 0-1
    recovery: float  # 0-1
    stress: float  # 0-1
    sync: float  # 0-1

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'rhythm': self.rhythm,
            'recovery': self.recovery,
            'stress': self.stress,
            'sync': self.sync
        }


@dataclass
class VitalityScore:
    """Complete vitality assessment."""
    user_id: str
    timestamp: datetime
    overall: float  # 0-1
    components: VitalityComponents
    trend: TrendDirection
    recommendations: List[str] = field(default_factory=list)
    insights: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'user_id': self.user_id,
            'timestamp': self.timestamp.isoformat(),
            'overall': self.overall,
            'components': self.components.to_dict(),
            'trend': self.trend.value,
            'recommendations': self.recommendations,
            'insights': self.insights
        }


@dataclass
class RhythmAnalysisResult:
    """Complete rhythm analysis output."""
    rhythm_profile: RhythmProfile
    risk_assessment: RiskAssessment
    vitality_score: VitalityScore

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            'user_id': self.rhythm_profile.user_id,
            'timestamp': self.rhythm_profile.timestamp.isoformat(),
            'rhythm_profile': self.rhythm_profile.to_dict(),
            'risk_assessment': self.risk_assessment.to_dict(),
            'vitality_score': self.vitality_score.to_dict()
        }
