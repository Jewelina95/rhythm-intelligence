"""
Trace logging system for DayPilot Rhythm Intelligence.
All logs are written to files in the trace/ directory for debugging purposes.
NO console logging - all logs are persisted to disk.
"""
import logging
import os
from datetime import datetime
from pathlib import Path
import json
import traceback
from typing import Any, Dict, Optional
import threading


class TraceLogger:
    """
    File-based trace logger that writes all logs to trace/ directory.
    Supports structured logging with JSON format for complex data.
    """

    _instances = {}
    _lock = threading.Lock()

    def __new__(cls, module_name: str):
        """Singleton pattern per module to avoid duplicate loggers."""
        with cls._lock:
            if module_name not in cls._instances:
                instance = super().__new__(cls)
                cls._instances[module_name] = instance
            return cls._instances[module_name]

    def __init__(self, module_name: str):
        """
        Initialize trace logger for a specific module.

        Args:
            module_name: Name of the module (e.g., 'circadian_analyzer', 'rhythm_agent')
        """
        if hasattr(self, '_initialized'):
            return

        self.module_name = module_name
        self.trace_dir = Path(__file__).parent.parent / 'trace'
        self.trace_dir.mkdir(exist_ok=True)

        # Create log files
        timestamp = datetime.now().strftime('%Y%m%d')
        self.log_file = self.trace_dir / f"{module_name}_{timestamp}.log"
        self.error_file = self.trace_dir / f"{module_name}_{timestamp}_errors.log"
        self.data_file = self.trace_dir / f"{module_name}_{timestamp}_data.jsonl"

        # Set up file logger
        self.logger = logging.getLogger(f"trace.{module_name}")
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers = []  # Clear any existing handlers

        # Main log file handler
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)

        # Error log file handler
        error_handler = logging.FileHandler(self.error_file, encoding='utf-8')
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(file_formatter)
        self.logger.addHandler(error_handler)

        # Prevent propagation to root logger (no console output)
        self.logger.propagate = False

        self._initialized = True
        self.info(f"TraceLogger initialized for {module_name}")

    def debug(self, message: str, **kwargs):
        """Log debug message with optional structured data."""
        self.logger.debug(message)
        if kwargs:
            self._log_structured_data('DEBUG', message, kwargs)

    def info(self, message: str, **kwargs):
        """Log info message with optional structured data."""
        self.logger.info(message)
        if kwargs:
            self._log_structured_data('INFO', message, kwargs)

    def warning(self, message: str, **kwargs):
        """Log warning message with optional structured data."""
        self.logger.warning(message)
        if kwargs:
            self._log_structured_data('WARNING', message, kwargs)

    def error(self, message: str, exception: Optional[Exception] = None, **kwargs):
        """Log error message with optional exception and structured data."""
        if exception:
            tb = traceback.format_exc()
            self.logger.error(f"{message}\nException: {str(exception)}\n{tb}")
            kwargs['exception'] = str(exception)
            kwargs['traceback'] = tb
        else:
            self.logger.error(message)

        if kwargs or exception:
            self._log_structured_data('ERROR', message, kwargs)

    def critical(self, message: str, exception: Optional[Exception] = None, **kwargs):
        """Log critical message with optional exception and structured data."""
        if exception:
            tb = traceback.format_exc()
            self.logger.critical(f"{message}\nException: {str(exception)}\n{tb}")
            kwargs['exception'] = str(exception)
            kwargs['traceback'] = tb
        else:
            self.logger.critical(message)

        if kwargs or exception:
            self._log_structured_data('CRITICAL', message, kwargs)

    def log_function_call(self, func_name: str, args: tuple = None, kwargs: dict = None):
        """Log function call with arguments."""
        args_str = str(args) if args else "()"
        kwargs_str = str(kwargs) if kwargs else "{}"
        self.debug(f"Function call: {func_name}{args_str} {kwargs_str}")

    def log_function_result(self, func_name: str, result: Any, execution_time: float = None):
        """Log function result and execution time."""
        time_str = f" (took {execution_time:.4f}s)" if execution_time else ""
        self.debug(f"Function result: {func_name} returned{time_str}", result=str(result)[:500])

    def log_data(self, event_type: str, data: Dict[str, Any], metadata: Optional[Dict] = None):
        """
        Log structured data in JSON Lines format for analysis.

        Args:
            event_type: Type of event (e.g., 'rhythm_analysis', 'risk_assessment')
            data: Main data payload
            metadata: Optional metadata
        """
        record = {
            'timestamp': datetime.now().isoformat(),
            'module': self.module_name,
            'event_type': event_type,
            'data': data,
            'metadata': metadata or {}
        }

        try:
            with open(self.data_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, default=str) + '\n')
        except Exception as e:
            self.error(f"Failed to log structured data: {e}", exception=e)

    def _log_structured_data(self, level: str, message: str, data: Dict):
        """Internal method to log structured data."""
        record = {
            'timestamp': datetime.now().isoformat(),
            'module': self.module_name,
            'level': level,
            'message': message,
            'data': data
        }

        try:
            with open(self.data_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(record, default=str) + '\n')
        except Exception as e:
            # Fallback to regular log if JSON logging fails
            self.logger.error(f"Failed to log structured data: {e}")

    def log_model_metrics(self, model_name: str, metrics: Dict[str, float], epoch: Optional[int] = None):
        """Log machine learning model metrics."""
        metadata = {'model': model_name}
        if epoch is not None:
            metadata['epoch'] = epoch

        self.log_data('model_metrics', metrics, metadata)
        self.info(f"Model metrics logged: {model_name}", metrics=metrics)

    def log_prediction(self, input_data: Dict, prediction: Dict, confidence: Optional[float] = None):
        """Log prediction input and output for debugging."""
        data = {
            'input': input_data,
            'prediction': prediction,
            'confidence': confidence
        }
        self.log_data('prediction', data)
        self.debug(f"Prediction made with confidence {confidence}")

    def log_rhythm_analysis(self, user_id: str, analysis_result: Dict):
        """Log rhythm analysis results."""
        self.log_data('rhythm_analysis', analysis_result, {'user_id': user_id})
        self.info(f"Rhythm analysis completed for user {user_id}")

    def log_risk_assessment(self, user_id: str, risk_data: Dict):
        """Log risk assessment results."""
        self.log_data('risk_assessment', risk_data, {'user_id': user_id})
        self.info(f"Risk assessment completed for user {user_id}")

    def log_vitality_score(self, user_id: str, score_data: Dict):
        """Log vitality score calculation."""
        self.log_data('vitality_score', score_data, {'user_id': user_id})
        self.info(f"Vitality score calculated for user {user_id}: {score_data.get('overall', 'N/A')}")


def get_logger(module_name: str) -> TraceLogger:
    """
    Get or create a trace logger for a module.

    Args:
        module_name: Name of the module

    Returns:
        TraceLogger instance for the module
    """
    return TraceLogger(module_name)
