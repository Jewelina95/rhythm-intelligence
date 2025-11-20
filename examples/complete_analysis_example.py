"""
Complete Analysis Example
Demonstrates the full workflow of DayPilot Rhythm Intelligence system.
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta
import random

sys.path.append(str(Path(__file__).parent.parent))

from utils.logger import get_logger
from utils.data_structures import SensorData
from agents.rhythm_modeling_agent import RhythmModelingAgent
from agents.cognitive_risk_agent import CognitiveRiskAgent
from agents.vitality_scorer_agent import VitalityScorerAgent
from learning.model_training import ModelTraining
from learning.pattern_memory import PatternMemory
from learning.adaptation_engine import AdaptationEngine


def create_sample_user_data(user_id: str, days: int = 7) -> list:
    """Create realistic sample data for a user."""
    logger = get_logger('example')
    logger.info(f"Creating {days} days of sample data for user {user_id}")

    data = []
    start_time = datetime.now() - timedelta(days=days)

    for day in range(days):
        for hour in range(24):
            timestamp = start_time + timedelta(days=day, hours=hour)

            # Simulate realistic patterns
            hour_of_day = timestamp.hour

            # HRV with circadian variation
            base_hrv = 55 + 20 * (
                0.8 * (1 if 8 <= hour_of_day <= 10 else 0) +
                0.6 * (1 if 16 <= hour_of_day <= 18 else 0) -
                0.7 * (1 if 13 <= hour_of_day <= 15 else 0)
            )
            hrv = base_hrv + random.gauss(0, 6)

            # Activity pattern
            if 22 <= hour_of_day or hour_of_day <= 6:
                activity = random.uniform(0, 0.1)  # Sleep
            elif 9 <= hour_of_day <= 17:
                activity = random.uniform(0.4, 0.85)  # Work
            else:
                activity = random.uniform(0.2, 0.5)  # Leisure

            # Light exposure
            if 6 <= hour_of_day <= 20:
                light = random.uniform(300, 1500)
            else:
                light = random.uniform(0, 20)

            sensor_data = SensorData(
                timestamp=timestamp,
                user_id=user_id,
                hrv=max(25, min(95, hrv)),
                heart_rate=random.uniform(62, 88),
                activity_level=activity,
                light_exposure=light,
                skin_temperature=random.uniform(35.6, 36.9)
            )

            data.append(sensor_data)

    return data


def main():
    """Run complete analysis example."""
    logger = get_logger('example')

    print("\n" + "=" * 80)
    print("DayPilot Rhythm Intelligence - Complete Analysis Example")
    print("=" * 80)

    user_id = "example_user_001"

    # Step 1: Generate sample data
    print("\n📊 Step 1: Generating 7 days of sample sensor data...")
    sensor_data = create_sample_user_data(user_id, days=7)
    print(f"   ✓ Generated {len(sensor_data)} data points")

    # Step 2: Initialize all components
    print("\n🤖 Step 2: Initializing AI agents and learning systems...")
    rhythm_agent = RhythmModelingAgent()
    risk_agent = CognitiveRiskAgent()
    vitality_agent = VitalityScorerAgent()
    trainer = ModelTraining()
    pattern_memory = PatternMemory()
    adaptation_engine = AdaptationEngine()
    print("   ✓ All components initialized")

    # Step 3: Train models
    print("\n🎓 Step 3: Training personalized models...")
    training_result = trainer.train_rhythm_prediction_model(
        sensor_data[:100],
        user_id=user_id
    )
    if training_result['success']:
        print(f"   ✓ Rhythm model trained (accuracy: {training_result['metrics']['accuracy']:.2%})")
    else:
        print(f"   ⚠ Model training skipped: {training_result.get('reason', 'unknown')}")

    # Step 4: Build rhythm profile
    print("\n🔄 Step 4: Building circadian rhythm profile...")
    rhythm_profile = rhythm_agent.build_rhythm_profile(
        user_id,
        sensor_data[-48:]  # Last 48 hours
    )
    print(f"   ✓ Rhythm Profile:")
    print(f"      - Circadian Phase: {rhythm_profile.circadian_phase:.1f}h")
    print(f"      - Amplitude: {rhythm_profile.rhythm_amplitude:.2f}")
    print(f"      - Stability: {rhythm_profile.stability_index:.2f}")
    print(f"      - Sync Score: {rhythm_profile.sync_score:.2f}")

    # Step 5: Assess risk
    print("\n⚠️  Step 5: Assessing cognitive risk...")
    risk_assessment = risk_agent.assess_current_risk(
        user_id,
        sensor_data[-1],
        rhythm_profile,
        sensor_data[-12:]
    )
    print(f"   ✓ Risk Assessment:")
    print(f"      - Risk Score: {risk_assessment.current_risk_score:.2f}")
    print(f"      - Risk Type: {risk_assessment.risk_type.value}")
    print(f"      - Duration: {risk_assessment.predicted_duration} min")
    print(f"      - Confidence: {risk_assessment.confidence:.2f}")

    # Step 6: Calculate vitality score
    print("\n💪 Step 6: Calculating vitality score...")
    vitality_score = vitality_agent.calculate_vitality_score(
        user_id,
        rhythm_profile,
        sensor_data[-24:],
        risk_assessment
    )
    print(f"   ✓ Vitality Score: {vitality_score.overall:.2f}")
    print(f"      - Rhythm: {vitality_score.components.rhythm:.2f}")
    print(f"      - Recovery: {vitality_score.components.recovery:.2f}")
    print(f"      - Stress: {vitality_score.components.stress:.2f}")
    print(f"      - Sync: {vitality_score.components.sync:.2f}")
    print(f"      - Trend: {vitality_score.trend.value}")

    # Step 7: Predict energy patterns
    print("\n🔮 Step 7: Predicting energy patterns (next 12 hours)...")
    predictions = rhythm_agent.predict_energy_patterns(
        user_id,
        sensor_data,
        forecast_hours=12
    )
    print(f"   ✓ Predictions (confidence: {predictions['confidence']:.2f}):")
    print(f"      - Peak times: {', '.join(predictions['peak_performance_times'])}")
    print(f"      - Low energy windows: {len(predictions.get('collapse_risk_windows', []))} identified")

    # Step 8: Store in pattern memory
    print("\n💾 Step 8: Storing patterns in long-term memory...")
    pattern_memory.store_rhythm_pattern(user_id, rhythm_profile)
    pattern_memory.store_vitality_score(user_id, vitality_score)
    print("   ✓ Patterns stored successfully")

    # Step 9: Optimize personalization
    print("\n⚙️  Step 9: Optimizing personalization parameters...")
    param_result = trainer.optimize_personalization_parameters(
        user_id,
        sensor_data
    )
    if param_result['success']:
        print("   ✓ Personalization optimized:")
        for key, value in param_result['parameters'].items():
            print(f"      - {key}: {value:.2f}" if isinstance(value, float) else f"      - {key}: {value}")

    # Step 10: Learn user behavior
    print("\n🧠 Step 10: Learning user behavior patterns...")
    # Simulate some interactions
    interactions = [
        {'timestamp': datetime.now() - timedelta(hours=i), 'type': 'view_dashboard'}
        for i in range(20)
    ]
    behavior_result = adaptation_engine.learn_user_behavior(
        user_id,
        interactions,
        sensor_data[-50:]
    )
    print(f"   ✓ Behavior patterns learned:")
    patterns = behavior_result.get('interaction_patterns', {})
    print(f"      - Interaction frequency: {patterns.get('interaction_frequency', 0):.1f}/day")
    print(f"      - Engagement level: {patterns.get('engagement_level', 0):.2f}")

    # Step 11: Identify improvement opportunities
    print("\n💡 Step 11: Identifying improvement opportunities...")
    opportunities = vitality_agent.identify_improvement_opportunities(
        user_id,
        vitality_score,
        rhythm_profile,
        sensor_data[-24:]
    )
    print(f"   ✓ Improvement opportunities identified:")
    for i, opp in enumerate(opportunities.get('quick_wins', [])[:3], 1):
        print(f"      {i}. {opp.get('action', 'N/A')} (impact: {opp.get('impact', 'N/A')})")

    # Step 12: Generate comprehensive report
    print("\n📋 Step 12: Generating comprehensive report...")
    report = {
        'user_id': user_id,
        'timestamp': datetime.now().isoformat(),
        'data_span': f"{len(sensor_data)} hours",
        'rhythm_profile': rhythm_profile.to_dict(),
        'risk_assessment': risk_assessment.to_dict(),
        'vitality_score': vitality_score.to_dict(),
        'predictions': predictions,
        'improvement_opportunities': opportunities
    }
    print("   ✓ Comprehensive report generated")

    # Summary
    print("\n" + "=" * 80)
    print("ANALYSIS SUMMARY")
    print("=" * 80)
    print(f"User ID: {user_id}")
    print(f"Overall Vitality: {vitality_score.overall:.2f}/1.00 ({vitality_score.trend.value})")
    print(f"Current Risk: {risk_assessment.current_risk_score:.2f}/1.00 ({risk_assessment.risk_type.value})")
    print(f"Rhythm Stability: {rhythm_profile.stability_index:.2f}/1.00")
    print(f"\nTop Recommendations:")
    for i, rec in enumerate(vitality_score.recommendations[:3], 1):
        print(f"  {i}. {rec}")

    print("\n📁 All analysis data has been logged to the trace/ directory")
    print("   Check the following files for detailed logs:")
    print("   - trace/rhythm_modeling_agent_*.log")
    print("   - trace/cognitive_risk_agent_*.log")
    print("   - trace/vitality_scorer_agent_*.log")
    print("   - trace/*_data.jsonl (structured data for analysis)")

    print("\n" + "=" * 80)
    print("✓ Complete analysis finished successfully!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
