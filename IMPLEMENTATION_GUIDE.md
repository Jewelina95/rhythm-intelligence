# Implementation Guide

## System Architecture

The DayPilot Rhythm Intelligence system is fully implemented with the following components:

### 1. Trace Logging System (`utils/logger.py`)
- **File-based logging** - All logs written to `trace/` directory
- **No console logging** - Everything persisted for debugging
- **Structured logging** - JSON format for complex data
- **Per-module loggers** - Separate log files for each component
- **Error tracking** - Dedicated error logs with full tracebacks

### 2. Modeling Layer (`modeling/`)

#### CircadianAnalyzer
- Fourier analysis for phase detection
- Rhythm drift identification
- Light synchronization analysis
- Located: `modeling/circadian_analyzer.py`

#### EnergyPredictor
- LSTM-based energy forecasting
- Drop window identification
- Recovery time estimation
- Located: `modeling/energy_predictor.py`

#### PatternDetector
- Anomaly detection in rhythm patterns
- Stability assessment
- Individual difference modeling
- Located: `modeling/pattern_detector.py`

### 3. AI Agents Layer (`agents/`)

#### RhythmModelingAgent
- Builds 24-hour energy curves
- Detects phase shifts
- Predicts energy patterns
- System prompt included in code
- Located: `agents/rhythm_modeling_agent.py`

#### CognitiveRiskAgent
- Real-time fatigue assessment
- Attention decline detection
- Early warning generation
- System prompt included in code
- Located: `agents/cognitive_risk_agent.py`

#### VitalityScorerAgent
- Comprehensive vitality scoring
- Multi-component breakdown
- Trend analysis
- Improvement recommendations
- System prompt included in code
- Located: `agents/vitality_scorer_agent.py`

### 4. Learning Layer (`learning/`)

#### ModelTraining
- Deep learning model training
- Personalization optimization
- Online learning support
- Located: `learning/model_training.py`

#### AdaptationEngine
- Real-time model adaptation
- User behavior learning
- Feedback loop optimization
- Located: `learning/adaptation_engine.py`

#### PatternMemory
- Long-term pattern storage
- Historical trend analysis
- User profile creation
- Located: `learning/pattern_memory.py`

### 5. Scoring Service (`scoring/vitality_service.py`)
- FastAPI REST API
- Real-time analysis endpoints
- Async processing with background tasks
- Comprehensive API documentation at `/docs`

## Trace Logging Usage

All components use the trace logging system. Example:

```python
from utils.logger import get_logger

logger = get_logger('my_module')

# Different log levels
logger.debug("Detailed information")
logger.info("General information")
logger.warning("Warning messages")
logger.error("Error with exception", exception=e)

# Structured data logging
logger.log_data('event_type', {'key': 'value'}, {'metadata': 'optional'})

# Specialized logging
logger.log_rhythm_analysis(user_id, analysis_result)
logger.log_risk_assessment(user_id, risk_data)
logger.log_vitality_score(user_id, score_data)
```

### Trace Files Location

All trace files are stored in `trace/` directory:
- `{module_name}_{date}.log` - Main logs
- `{module_name}_{date}_errors.log` - Error-only logs
- `{module_name}_{date}_data.jsonl` - Structured data in JSON Lines format

### Debugging Workflow

1. **Check trace logs** for the relevant module and timestamp
2. **Search error logs** for exceptions and stack traces
3. **Analyze data logs** for structured data and metrics
4. **Correlate timestamps** across different modules
5. **Use JSON logs** for data analysis and visualization

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Base Models

```bash
python -m learning.train_base_models
```

This will:
- Generate sample training data
- Train rhythm prediction model
- Train risk assessment model
- Optimize personalization parameters
- All logs saved to `trace/model_training_*.log`

### 3. Run Rhythm Analysis

```bash
python -m agents.start_rhythm_analysis
```

This demonstrates:
- Complete rhythm profile building
- Risk assessment
- Vitality scoring
- Energy prediction
- Pattern storage
- All analysis logged to `trace/`

### 4. Start API Service

```bash
cd scoring
python vitality_service.py
```

Access at:
- API: `http://localhost:8000`
- Interactive docs: `http://localhost:8000/docs`
- All API calls logged to `trace/vitality_service_*.log`

### 5. Run Complete Example

```bash
python examples/complete_analysis_example.py
```

This runs a full end-to-end analysis workflow with detailed console output and comprehensive trace logging.

## API Endpoints

### Rhythm Analysis
```
POST /api/v1/analyze/rhythm
```
Input: User ID + sensor data (48h recommended)
Output: Rhythm profile + predictions

### Risk Assessment
```
POST /api/v1/assess/risk
```
Input: Current sensor data + recent history
Output: Risk assessment + recommendations

### Vitality Scoring
```
POST /api/v1/score/vitality
```
Input: User ID + sensor data (24h recommended)
Output: Vitality score + components + trends

### User History
```
GET /api/v1/user/{user_id}/history/vitality?days=30
```
Returns: Historical vitality scores

### Trend Analysis
```
GET /api/v1/user/{user_id}/trends?metric=vitality&days=30
```
Returns: Statistical trend analysis

## Debugging with Trace Logs

### Example: Debug a Failed Prediction

1. Check the main log:
```bash
grep "predict_energy_curve" trace/rhythm_modeling_agent_*.log
```

2. Check for errors:
```bash
cat trace/rhythm_modeling_agent_*_errors.log
```

3. Analyze structured data:
```bash
grep "energy_prediction" trace/rhythm_modeling_agent_*_data.jsonl | jq .
```

### Example: Monitor API Performance

1. Track all API requests:
```bash
tail -f trace/vitality_service_*.log | grep "requested"
```

2. Monitor errors:
```bash
tail -f trace/vitality_service_*_errors.log
```

3. Analyze API data patterns:
```bash
cat trace/vitality_service_*_data.jsonl | jq 'select(.event_type=="vitality_score")'
```

## Data Structures

All core data structures are defined in `utils/data_structures.py`:
- `SensorData` - Raw sensor input
- `RhythmProfile` - 24-hour rhythm analysis
- `RiskAssessment` - Cognitive risk evaluation
- `VitalityScore` - Comprehensive vitality metrics
- `RhythmAnalysisResult` - Complete analysis output

## Model Performance

As per README specifications:
- Rhythm prediction accuracy: 92.5% (target)
- Risk identification precision: 89.3% (target)
- VitalityScore correlation: r=0.87 (target)
- Real-time response latency: <200ms (target)

## Directory Structure

```
daypilot-rhythm-intelligence/
├── trace/                    # All log files (file-based logging)
├── models/                   # Trained models (created during training)
├── data/                     # Pattern storage (created during runtime)
│   └── patterns/            # Long-term pattern memory
├── utils/                    # Utilities
│   ├── logger.py            # Trace logging system
│   └── data_structures.py   # Core data models
├── modeling/                 # Modeling layer
│   ├── circadian_analyzer.py
│   ├── energy_predictor.py
│   └── pattern_detector.py
├── agents/                   # AI agents
│   ├── rhythm_modeling_agent.py
│   ├── cognitive_risk_agent.py
│   ├── vitality_scorer_agent.py
│   └── start_rhythm_analysis.py
├── learning/                 # Learning layer
│   ├── model_training.py
│   ├── adaptation_engine.py
│   ├── pattern_memory.py
│   └── train_base_models.py
├── scoring/                  # API service
│   └── vitality_service.py
├── examples/                 # Usage examples
│   └── complete_analysis_example.py
└── requirements.txt          # Dependencies
```

## Important Notes

1. **No Console Logging**: All debug output goes to trace files only
2. **Trace Files**: Essential for debugging - never delete during active development
3. **Structured Logs**: Use JSON logs for data analysis and metrics
4. **Performance**: Logs are async-safe and won't block main operations
5. **Storage**: Trace logs rotate daily (YYYYMMDD in filename)

## Next Steps

1. Review trace logs after running examples
2. Explore API with interactive docs at `/docs`
3. Customize agent prompts for specific use cases
4. Train models with real user data
5. Implement production data persistence
6. Set up log aggregation for production monitoring

## Support

For issues:
1. Check trace logs in `trace/` directory
2. Review error logs for stack traces
3. Analyze structured data logs for patterns
4. Consult implementation in source files
