"""
Start Rhythm Analysis - 启动节律分析
Demonstration script for running rhythm analysis with AI agents.
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta
import random

sys.path.append(str(Path(__file__).parent.parent))

from utils.logger import get_logger
from utils.data_structures import SensorData, RhythmAnalysisResult
from agents.rhythm_modeling_agent import RhythmModelingAgent
from agents.cognitive_risk_agent import CognitiveRiskAgent
from agents.vitality_scorer_agent import VitalityScorerAgent
from learning.pattern_memory import PatternMemory


def generate_sample_sensor_data(hours: int = 48) -> list:
    """Generate sample sensor data for demonstration."""
    logger = get_logger('start_rhythm_analysis')
    logger.info(f"Generating {hours} hours of sample sensor data")

    data = []
    start_time = datetime.now() - timedelta(hours=hours)

    for hour in range(hours):
        timestamp = start_time + timedelta(hours=hour)
        hour_of_day = timestamp.hour

        # Simulate realistic circadian pattern
        base_hrv = 50 + 25 * (
            0.8 * (1 if 9 <= hour_of_day <= 11 else 0) +  # Morning peak
            0.6 * (1 if 15 <= hour_of_day <= 17 else 0) -  # Afternoon recovery
            0.9 * (1 if 13 <= hour_of_day <= 15 else 0)    # Afternoon dip
        )

        hrv = base_hrv + random.gauss(0, 8)

        # Activity pattern
        if 22 <= hour_of_day or hour_of_day <= 6:
            activity = random.uniform(0, 0.15)
        elif 9 <= hour_of_day <= 17:
            activity = random.uniform(0.5, 0.9)
        else:
            activity = random.uniform(0.2, 0.5)

        sensor_data = SensorData(
            timestamp=timestamp,
            user_id="demo_user",
            hrv=max(20, min(100, hrv)),
            heart_rate=random.uniform(65, 85),
            activity_level=activity,
            light_exposure=random.uniform(200, 1200) if 6 <= hour_of_day <= 20 else random.uniform(0, 30),
            skin_temperature=random.uniform(35.8, 36.8)
        )

        data.append(sensor_data)

    logger.info(f"Generated {len(data)} sensor data points")
    return data


def main():
    """Main analysis demonstration."""
    logger = get_logger('start_rhythm_analysis')

    logger.info("=" * 70)
    logger.info("DayPilot Rhythm Intelligence - AI Analysis Engine")
    logger.info("=" * 70)

    # Initialize AI agents
    logger.info("\nInitializing AI Agents...")
    rhythm_agent = RhythmModelingAgent()
    risk_agent = CognitiveRiskAgent()
    vitality_agent = VitalityScorerAgent()
    pattern_memory = PatternMemory()

    logger.info("✓ All AI agents initialized")

    # Generate sample data
    logger.info("\nGenerating sample sensor data...")
    sensor_data = generate_sample_sensor_data(hours=48)
    logger.info(f"✓ Generated {len(sensor_data)} hours of sensor data")

    # Step 1: Build rhythm profile
    logger.info("\n" + "=" * 70)
    logger.info("STEP 1: Building Circadian Rhythm Profile")
    logger.info("=" * 70)

    rhythm_profile = rhythm_agent.build_rhythm_profile(
        user_id="demo_user",
        sensor_data=sensor_data
    )

    logger.info("\nRhythm Profile Results:")
    logger.info(f"  • Circadian Phase: {rhythm_profile.circadian_phase:.2f} hours")
    logger.info(f"  • Rhythm Amplitude: {rhythm_profile.rhythm_amplitude:.2f}")
    logger.info(f"  • Stability Index: {rhythm_profile.stability_index:.2f}")
    logger.info(f"  • Sync Score: {rhythm_profile.sync_score:.2f}")
    logger.info(f"  • Peak Times: {', '.join(rhythm_profile.peak_times)}")
    logger.info(f"  • Low Energy Windows: {', '.join(rhythm_profile.low_energy_windows)}")

    # Step 2: Assess cognitive risk
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: Assessing Cognitive Risk")
    logger.info("=" * 70)

    current_data = sensor_data[-1]
    risk_assessment = risk_agent.assess_current_risk(
        user_id="demo_user",
        current_data=current_data,
        rhythm_profile=rhythm_profile,
        recent_history=sensor_data[-12:]
    )

    logger.info("\nRisk Assessment Results:")
    logger.info(f"  • Risk Score: {risk_assessment.current_risk_score:.2f}")
    logger.info(f"  • Risk Type: {risk_assessment.risk_type.value}")
    logger.info(f"  • Predicted Duration: {risk_assessment.predicted_duration} minutes")
    logger.info(f"  • Confidence: {risk_assessment.confidence:.2f}")
    logger.info(f"  • Recommendations:")
    for rec in risk_assessment.recommendations:
        logger.info(f"    - {rec}")

    # Step 3: Calculate vitality score
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: Calculating Vitality Score")
    logger.info("=" * 70)

    vitality_score = vitality_agent.calculate_vitality_score(
        user_id="demo_user",
        rhythm_profile=rhythm_profile,
        recent_sensor_data=sensor_data,
        risk_assessment=risk_assessment
    )

    logger.info("\nVitality Score Results:")
    logger.info(f"  • Overall Score: {vitality_score.overall:.2f}")
    logger.info(f"  • Trend: {vitality_score.trend.value}")
    logger.info(f"  • Component Breakdown:")
    logger.info(f"    - Rhythm: {vitality_score.components.rhythm:.2f}")
    logger.info(f"    - Recovery: {vitality_score.components.recovery:.2f}")
    logger.info(f"    - Stress: {vitality_score.components.stress:.2f}")
    logger.info(f"    - Sync: {vitality_score.components.sync:.2f}")
    logger.info(f"  • Insights: {vitality_score.insights}")
    logger.info(f"  • Recommendations:")
    for rec in vitality_score.recommendations:
        logger.info(f"    - {rec}")

    # Step 4: Predict energy patterns
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: Predicting Energy Patterns (Next 12 Hours)")
    logger.info("=" * 70)

    predictions = rhythm_agent.predict_energy_patterns(
        user_id="demo_user",
        sensor_data=sensor_data,
        forecast_hours=12
    )

    logger.info("\nEnergy Predictions:")
    logger.info(f"  • Forecast Confidence: {predictions['confidence']:.2f}")
    logger.info(f"  • Peak Performance Times: {', '.join(predictions['peak_performance_times'])}")
    logger.info(f"  • Collapse Risk Windows: {len(predictions['collapse_risk_windows'])} identified")

    # Step 5: Store patterns
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: Storing Patterns in Memory")
    logger.info("=" * 70)

    pattern_memory.store_rhythm_pattern("demo_user", rhythm_profile)
    pattern_memory.store_vitality_score("demo_user", vitality_score)

    logger.info("✓ Rhythm profile stored")
    logger.info("✓ Vitality score stored")

    # Create comprehensive analysis result
    logger.info("\n" + "=" * 70)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 70)

    analysis_result = RhythmAnalysisResult(
        rhythm_profile=rhythm_profile,
        risk_assessment=risk_assessment,
        vitality_score=vitality_score
    )

    logger.info("\nComplete Analysis Summary:")
    logger.info(f"  User ID: {analysis_result.rhythm_profile.user_id}")
    logger.info(f"  Timestamp: {analysis_result.rhythm_profile.timestamp}")
    logger.info(f"  Overall Vitality: {analysis_result.vitality_score.overall:.2f}")
    logger.info(f"  Current Risk: {analysis_result.risk_assessment.current_risk_score:.2f}")
    logger.info(f"  Rhythm Stability: {analysis_result.rhythm_profile.stability_index:.2f}")

    logger.info("\n" + "=" * 70)
    logger.info("All analysis results have been logged to trace/ directory")
    logger.info("Check trace/ folder for detailed debugging information")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
