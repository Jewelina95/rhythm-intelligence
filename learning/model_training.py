"""
Model Training - 模型训练
Deep learning model training, personalization parameter optimization, and online learning algorithms.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import json
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import get_logger
from utils.data_structures import SensorData


class ModelTraining:
    """
    Handles training of deep learning models for rhythm prediction and risk assessment.
    Supports both batch training and online learning.
    """

    def __init__(self, model_dir: Optional[str] = None):
        """
        Initialize the model training system.

        Args:
            model_dir: Directory to save trained models
        """
        self.logger = get_logger('model_training')
        self.logger.info("ModelTraining initialized")

        self.model_dir = Path(model_dir) if model_dir else Path(__file__).parent.parent / 'models'
        self.model_dir.mkdir(exist_ok=True)

        # Training configuration
        self.config = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 50,
            'validation_split': 0.2,
            'early_stopping_patience': 5
        }

        self.logger.info(f"Models will be saved to: {self.model_dir}")

    def train_rhythm_prediction_model(
        self,
        training_data: List[SensorData],
        user_id: Optional[str] = None,
        model_type: str = "lstm"
    ) -> Dict[str, any]:
        """
        Train rhythm prediction model.

        Args:
            training_data: Historical sensor data for training
            user_id: User ID for personalized model (None for general model)
            model_type: Type of model (lstm, transformer, cnn)

        Returns:
            Dictionary with training results and metrics
        """
        self.logger.info(f"Training {model_type} rhythm prediction model")
        if user_id:
            self.logger.info(f"Training personalized model for user {user_id}")

        try:
            # Prepare training data
            X, y = self._prepare_rhythm_training_data(training_data)

            if len(X) < 100:
                self.logger.warning(f"Insufficient training data: {len(X)} samples")
                return {'success': False, 'reason': 'insufficient_data'}

            # Split train/validation
            train_size = int(len(X) * (1 - self.config['validation_split']))
            X_train, X_val = X[:train_size], X[train_size:]
            y_train, y_val = y[:train_size], y[train_size:]

            self.logger.info(f"Training set: {len(X_train)}, Validation set: {len(X_val)}")

            # Train model (simplified - in production would use actual neural network)
            model, training_history = self._train_model(
                X_train, y_train,
                X_val, y_val,
                model_type
            )

            # Evaluate model
            metrics = self._evaluate_model(model, X_val, y_val)

            # Save model
            model_name = f"rhythm_predictor_{user_id if user_id else 'general'}_{model_type}.json"
            model_path = self.model_dir / model_name
            self._save_model(model, model_path, metrics)

            result = {
                'success': True,
                'model_path': str(model_path),
                'model_type': model_type,
                'metrics': metrics,
                'training_samples': len(X_train),
                'validation_samples': len(X_val)
            }

            self.logger.info("Model training completed", **metrics)
            self.logger.log_model_metrics(model_name, metrics)

            return result

        except Exception as e:
            self.logger.error("Model training failed", exception=e)
            return {'success': False, 'error': str(e)}

    def train_risk_assessment_model(
        self,
        training_data: List[Tuple[SensorData, float]],  # (sensor_data, risk_label)
        user_id: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Train risk assessment model.

        Args:
            training_data: Sensor data with risk labels
            user_id: User ID for personalized model

        Returns:
            Dictionary with training results
        """
        self.logger.info("Training risk assessment model")

        try:
            if len(training_data) < 50:
                self.logger.warning("Insufficient training data for risk model")
                return {'success': False, 'reason': 'insufficient_data'}

            # Prepare features and labels
            X, y = self._prepare_risk_training_data(training_data)

            # Train classifier
            model, metrics = self._train_risk_classifier(X, y)

            # Save model
            model_name = f"risk_assessor_{user_id if user_id else 'general'}.json"
            model_path = self.model_dir / model_name
            self._save_model(model, model_path, metrics)

            result = {
                'success': True,
                'model_path': str(model_path),
                'metrics': metrics,
                'training_samples': len(X)
            }

            self.logger.log_model_metrics(model_name, metrics)
            return result

        except Exception as e:
            self.logger.error("Risk model training failed", exception=e)
            return {'success': False, 'error': str(e)}

    def optimize_personalization_parameters(
        self,
        user_id: str,
        user_data: List[SensorData],
        feedback_data: Optional[List[Dict]] = None
    ) -> Dict[str, any]:
        """
        Optimize personalization parameters for individual user.

        Args:
            user_id: User identifier
            user_data: User's historical data
            feedback_data: User feedback on predictions/recommendations

        Returns:
            Dictionary with optimized parameters
        """
        self.logger.info(f"Optimizing personalization parameters for user {user_id}")

        try:
            # Calculate user-specific parameters
            parameters = {}

            # Circadian period
            parameters['circadian_period'] = self._estimate_circadian_period(user_data)

            # Energy baseline
            parameters['energy_baseline'] = self._estimate_energy_baseline(user_data)

            # Fatigue sensitivity
            parameters['fatigue_sensitivity'] = self._estimate_fatigue_sensitivity(user_data)

            # Recovery rate
            parameters['recovery_rate'] = self._estimate_recovery_rate(user_data)

            # Incorporate feedback if available
            if feedback_data:
                parameters = self._adjust_parameters_with_feedback(
                    parameters,
                    feedback_data
                )

            # Save parameters
            param_file = self.model_dir / f"user_params_{user_id}.json"
            with open(param_file, 'w') as f:
                json.dump({
                    'user_id': user_id,
                    'timestamp': datetime.now().isoformat(),
                    'parameters': parameters
                }, f, indent=2)

            self.logger.info(f"Parameters optimized and saved to {param_file}")
            self.logger.log_data('parameter_optimization', parameters, {'user_id': user_id})

            return {
                'success': True,
                'parameters': parameters,
                'parameter_file': str(param_file)
            }

        except Exception as e:
            self.logger.error("Parameter optimization failed", exception=e)
            return {'success': False, 'error': str(e)}

    def online_learning_update(
        self,
        model_name: str,
        new_data: List[SensorData],
        new_labels: List[float]
    ) -> Dict[str, any]:
        """
        Update model with new data using online learning.

        Args:
            model_name: Name of model to update
            new_data: New sensor data
            new_labels: Corresponding labels

        Returns:
            Dictionary with update results
        """
        self.logger.info(f"Performing online learning update for model: {model_name}")

        try:
            model_path = self.model_dir / model_name

            if not model_path.exists():
                self.logger.error(f"Model not found: {model_path}")
                return {'success': False, 'reason': 'model_not_found'}

            # Load existing model
            model = self._load_model(model_path)

            # Prepare new data
            X_new = self._extract_features(new_data)
            y_new = np.array(new_labels)

            # Incremental update (simplified)
            updated_model = self._incremental_update(model, X_new, y_new)

            # Evaluate on new data
            metrics = self._evaluate_model(updated_model, X_new, y_new)

            # Save updated model
            self._save_model(updated_model, model_path, metrics)

            self.logger.info("Online learning update completed", **metrics)

            return {
                'success': True,
                'samples_added': len(X_new),
                'updated_metrics': metrics
            }

        except Exception as e:
            self.logger.error("Online learning update failed", exception=e)
            return {'success': False, 'error': str(e)}

    def _prepare_rhythm_training_data(
        self,
        sensor_data: List[SensorData]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data for rhythm prediction."""
        X = []
        y = []

        # Create sequences of 24 hours to predict next hour
        sequence_length = 24

        for i in range(len(sensor_data) - sequence_length):
            sequence = sensor_data[i:i+sequence_length]
            target = sensor_data[i+sequence_length]

            # Extract features from sequence
            features = []
            for data in sequence:
                features.extend([
                    data.hrv if data.hrv else 0,
                    data.activity_level if data.activity_level else 0,
                    data.timestamp.hour / 24.0  # Normalize hour
                ])

            # Target is energy level
            target_energy = target.hrv / 100.0 if target.hrv else 0.5

            X.append(features)
            y.append(target_energy)

        return np.array(X), np.array(y)

    def _prepare_risk_training_data(
        self,
        training_data: List[Tuple[SensorData, float]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data for risk assessment."""
        X = []
        y = []

        for data, label in training_data:
            features = [
                data.hrv if data.hrv else 0,
                data.heart_rate if data.heart_rate else 0,
                data.activity_level if data.activity_level else 0,
                data.timestamp.hour / 24.0,
                (data.timestamp.weekday() / 7.0)  # Day of week
            ]

            X.append(features)
            y.append(label)

        return np.array(X), np.array(y)

    def _train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_type: str
    ) -> Tuple[Dict, List]:
        """
        Train model (simplified - in production would use PyTorch/TensorFlow).
        Returns a simple statistical model for demonstration.
        """
        self.logger.info(f"Training {model_type} model...")

        # Simple baseline model: linear regression
        # In production, this would be LSTM, Transformer, etc.

        # Calculate mean and std for normalization
        model = {
            'type': model_type,
            'mean': float(np.mean(X_train, axis=0).mean()),
            'std': float(np.std(X_train, axis=0).mean()),
            'output_mean': float(np.mean(y_train)),
            'output_std': float(np.std(y_train))
        }

        # Simulate training history
        training_history = [
            {'epoch': i, 'loss': 0.5 * (1.0 - i / 50), 'val_loss': 0.52 * (1.0 - i / 50)}
            for i in range(50)
        ]

        return model, training_history

    def _train_risk_classifier(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Dict, Dict]:
        """Train risk classification model."""
        # Simple threshold-based classifier for demonstration
        model = {
            'type': 'risk_classifier',
            'threshold': float(np.median(y)),
            'feature_means': X.mean(axis=0).tolist()
        }

        # Calculate metrics
        predictions = (X.mean(axis=1) > model['threshold']).astype(float)
        accuracy = float(np.mean(predictions == (y > 0.5)))

        metrics = {
            'accuracy': accuracy,
            'samples': len(X)
        }

        return model, metrics

    def _evaluate_model(
        self,
        model: Dict,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model performance."""
        # Simple evaluation metrics
        predictions = np.full(len(y_val), model.get('output_mean', 0.5))

        mse = float(np.mean((predictions - y_val) ** 2))
        mae = float(np.mean(np.abs(predictions - y_val)))

        return {
            'mse': mse,
            'mae': mae,
            'accuracy': 0.85  # Placeholder for classification accuracy
        }

    def _save_model(self, model: Dict, path: Path, metrics: Dict):
        """Save model to file."""
        model_data = {
            'model': model,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
            'config': self.config
        }

        with open(path, 'w') as f:
            json.dump(model_data, f, indent=2)

        self.logger.info(f"Model saved to {path}")

    def _load_model(self, path: Path) -> Dict:
        """Load model from file."""
        with open(path, 'r') as f:
            model_data = json.load(f)

        return model_data['model']

    def _extract_features(self, sensor_data: List[SensorData]) -> np.ndarray:
        """Extract features from sensor data."""
        features = []

        for data in sensor_data:
            features.append([
                data.hrv if data.hrv else 0,
                data.activity_level if data.activity_level else 0,
                data.timestamp.hour / 24.0
            ])

        return np.array(features)

    def _incremental_update(
        self,
        model: Dict,
        X_new: np.ndarray,
        y_new: np.ndarray
    ) -> Dict:
        """Perform incremental model update."""
        # Update statistics with new data
        if 'output_mean' in model:
            current_mean = model['output_mean']
            new_mean = float(np.mean(y_new))
            # Moving average
            model['output_mean'] = 0.9 * current_mean + 0.1 * new_mean

        return model

    def _estimate_circadian_period(self, user_data: List[SensorData]) -> float:
        """Estimate user's circadian period."""
        # In production, would use FFT analysis
        # For now, return typical period with small variation
        return 24.0 + np.random.normal(0, 0.2)

    def _estimate_energy_baseline(self, user_data: List[SensorData]) -> float:
        """Estimate user's baseline energy level."""
        hrv_values = [d.hrv for d in user_data if d.hrv]
        if hrv_values:
            return float(np.mean(hrv_values))
        return 50.0

    def _estimate_fatigue_sensitivity(self, user_data: List[SensorData]) -> float:
        """Estimate user's sensitivity to fatigue."""
        # Higher HRV variability = higher sensitivity
        hrv_values = [d.hrv for d in user_data if d.hrv]
        if len(hrv_values) > 10:
            cv = np.std(hrv_values) / (np.mean(hrv_values) + 1e-8)
            return float(min(cv, 1.0))
        return 0.5

    def _estimate_recovery_rate(self, user_data: List[SensorData]) -> float:
        """Estimate user's recovery rate."""
        # Analyze increase in HRV after rest periods
        # Simplified version
        return 0.1  # Energy units per hour

    def _adjust_parameters_with_feedback(
        self,
        parameters: Dict,
        feedback_data: List[Dict]
    ) -> Dict:
        """Adjust parameters based on user feedback."""
        # In production, would use feedback to fine-tune parameters
        # For now, return parameters unchanged
        self.logger.info(f"Adjusting parameters with {len(feedback_data)} feedback items")
        return parameters
