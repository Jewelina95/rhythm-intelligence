"""
Train Base Models - 基础模型训练脚本
Trains initial rhythm prediction and risk assessment models.
"""
import sys
from pathlib import Path
from datetime import datetime, timedelta
import random

sys.path.append(str(Path(__file__).parent.parent))

from utils.logger import get_logger
from utils.data_structures import SensorData
from learning.model_training import ModelTraining


def generate_sample_data(days: int = 30) -> list:
    """Generate sample sensor data for training."""
    logger = get_logger('train_base_models')
    logger.info(f"Generating {days} days of sample training data")

    data = []
    start_time = datetime.now() - timedelta(days=days)

    for day in range(days):
        for hour in range(24):
            timestamp = start_time + timedelta(days=day, hours=hour)

            # Simulate circadian rhythm pattern
            # HRV peaks in morning and evening, dips in afternoon
            base_hrv = 60 + 20 * (1 + 0.5 * (
                0.7 * (1 if 8 <= hour <= 11 else 0) +  # Morning peak
                0.5 * (1 if 15 <= hour <= 18 else 0) -  # Evening peak
                0.8 * (1 if 13 <= hour <= 15 else 0)    # Afternoon dip
            ))

            # Add some noise
            hrv = base_hrv + random.gauss(0, 5)

            # Activity pattern
            if 22 <= hour or hour <= 6:
                activity = random.uniform(0, 0.2)  # Sleep
            elif 9 <= hour <= 17:
                activity = random.uniform(0.4, 0.8)  # Work
            else:
                activity = random.uniform(0.2, 0.6)  # Moderate

            sensor_data = SensorData(
                timestamp=timestamp,
                user_id="training_user",
                hrv=max(20, min(100, hrv)),
                heart_rate=random.uniform(60, 90),
                activity_level=activity,
                light_exposure=random.uniform(100, 1000) if 6 <= hour <= 20 else random.uniform(0, 50),
                skin_temperature=random.uniform(35.5, 37.0)
            )

            data.append(sensor_data)

    logger.info(f"Generated {len(data)} data points")
    return data


def main():
    """Main training script."""
    logger = get_logger('train_base_models')
    logger.info("=" * 60)
    logger.info("Starting Base Model Training")
    logger.info("=" * 60)

    # Initialize trainer
    trainer = ModelTraining()

    # Generate training data
    logger.info("Step 1: Generating training data")
    training_data = generate_sample_data(days=30)

    # Train rhythm prediction model
    logger.info("Step 2: Training rhythm prediction model")
    rhythm_result = trainer.train_rhythm_prediction_model(
        training_data,
        model_type="lstm"
    )

    if rhythm_result['success']:
        logger.info(f"✓ Rhythm model trained successfully")
        logger.info(f"  Model path: {rhythm_result['model_path']}")
        logger.info(f"  Training samples: {rhythm_result['training_samples']}")
        logger.info(f"  Validation samples: {rhythm_result['validation_samples']}")
        logger.info(f"  Metrics: {rhythm_result['metrics']}")
    else:
        logger.error(f"✗ Rhythm model training failed: {rhythm_result.get('reason', 'unknown')}")

    # Generate labeled data for risk model
    logger.info("Step 3: Generating labeled risk data")
    risk_training_data = [
        (data, random.uniform(0, 1))  # Random risk labels for demonstration
        for data in training_data[:500]
    ]

    # Train risk assessment model
    logger.info("Step 4: Training risk assessment model")
    risk_result = trainer.train_risk_assessment_model(risk_training_data)

    if risk_result['success']:
        logger.info(f"✓ Risk model trained successfully")
        logger.info(f"  Model path: {risk_result['model_path']}")
        logger.info(f"  Training samples: {risk_result['training_samples']}")
        logger.info(f"  Metrics: {risk_result['metrics']}")
    else:
        logger.error(f"✗ Risk model training failed: {risk_result.get('reason', 'unknown')}")

    # Optimize personalization parameters
    logger.info("Step 5: Optimizing personalization parameters")
    param_result = trainer.optimize_personalization_parameters(
        "sample_user",
        training_data[:100]
    )

    if param_result['success']:
        logger.info(f"✓ Personalization parameters optimized")
        logger.info(f"  Parameters: {param_result['parameters']}")
    else:
        logger.error(f"✗ Parameter optimization failed")

    logger.info("=" * 60)
    logger.info("Base Model Training Complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
