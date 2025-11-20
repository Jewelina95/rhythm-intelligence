"""
Vitality Service - Real-time API service for rhythm analysis and vitality scoring.
Built with FastAPI for high-performance real-time assessments.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from utils.logger import get_logger
from utils.data_structures import SensorData, RhythmProfile, RiskAssessment, VitalityScore
from agents.rhythm_modeling_agent import RhythmModelingAgent
from agents.cognitive_risk_agent import CognitiveRiskAgent
from agents.vitality_scorer_agent import VitalityScorerAgent
from learning.pattern_memory import PatternMemory

# Initialize FastAPI app
app = FastAPI(
    title="DayPilot Rhythm Intelligence API",
    description="AI-powered circadian rhythm analysis and vitality scoring",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize logger
logger = get_logger('vitality_service')

# Initialize AI agents
rhythm_agent = RhythmModelingAgent()
risk_agent = CognitiveRiskAgent()
vitality_agent = VitalityScorerAgent()
pattern_memory = PatternMemory()

logger.info("Vitality Service initialized with all AI agents")


# Pydantic models for API
class SensorDataInput(BaseModel):
    """Input model for sensor data."""
    timestamp: str = Field(..., description="ISO format timestamp")
    user_id: str = Field(..., description="User identifier")
    heart_rate: Optional[float] = Field(None, description="Heart rate in BPM")
    hrv: Optional[float] = Field(None, description="Heart rate variability in ms")
    activity_level: Optional[float] = Field(None, ge=0, le=1, description="Activity level 0-1")
    sleep_stage: Optional[str] = Field(None, description="Current sleep stage")
    light_exposure: Optional[float] = Field(None, description="Light exposure in lux")
    skin_temperature: Optional[float] = Field(None, description="Skin temperature in Celsius")


class RhythmAnalysisRequest(BaseModel):
    """Request model for rhythm analysis."""
    user_id: str
    sensor_data: List[SensorDataInput]
    include_predictions: bool = True
    forecast_hours: int = Field(12, ge=1, le=48)


class VitalityAssessmentRequest(BaseModel):
    """Request model for vitality assessment."""
    user_id: str
    sensor_data: List[SensorDataInput]
    include_trends: bool = True


class RiskAssessmentRequest(BaseModel):
    """Request model for risk assessment."""
    user_id: str
    current_sensor_data: SensorDataInput
    recent_history: Optional[List[SensorDataInput]] = None


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "DayPilot Rhythm Intelligence API",
        "version": "1.0.0",
        "status": "operational"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    logger.debug("Health check requested")
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "agents": {
            "rhythm_modeling": "operational",
            "cognitive_risk": "operational",
            "vitality_scorer": "operational"
        }
    }


@app.post("/api/v1/analyze/rhythm")
async def analyze_rhythm(request: RhythmAnalysisRequest, background_tasks: BackgroundTasks):
    """
    Analyze circadian rhythm and build energy profile.

    Returns comprehensive rhythm analysis including phase, stability, and predictions.
    """
    logger.info(f"Rhythm analysis requested for user {request.user_id}")

    try:
        # Convert input data to SensorData objects
        sensor_data = [
            SensorData(
                timestamp=datetime.fromisoformat(d.timestamp),
                user_id=d.user_id,
                heart_rate=d.heart_rate,
                hrv=d.hrv,
                activity_level=d.activity_level,
                sleep_stage=d.sleep_stage,
                light_exposure=d.light_exposure,
                skin_temperature=d.skin_temperature
            )
            for d in request.sensor_data
        ]

        # Build rhythm profile
        rhythm_profile = rhythm_agent.build_rhythm_profile(
            request.user_id,
            sensor_data
        )

        # Store pattern in background
        background_tasks.add_task(
            pattern_memory.store_rhythm_pattern,
            request.user_id,
            rhythm_profile
        )

        # Include predictions if requested
        predictions = None
        if request.include_predictions:
            predictions = rhythm_agent.predict_energy_patterns(
                request.user_id,
                sensor_data,
                request.forecast_hours
            )

        response = {
            "user_id": request.user_id,
            "timestamp": datetime.now().isoformat(),
            "rhythm_profile": rhythm_profile.to_dict(),
            "predictions": predictions
        }

        logger.info(f"Rhythm analysis completed for user {request.user_id}")

        return response

    except Exception as e:
        logger.error(f"Rhythm analysis failed for user {request.user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/api/v1/assess/risk")
async def assess_risk(request: RiskAssessmentRequest):
    """
    Assess cognitive fatigue and performance risks.

    Returns real-time risk assessment with recommendations.
    """
    logger.info(f"Risk assessment requested for user {request.user_id}")

    try:
        # Convert current sensor data
        current_data = SensorData(
            timestamp=datetime.fromisoformat(request.current_sensor_data.timestamp),
            user_id=request.current_sensor_data.user_id,
            heart_rate=request.current_sensor_data.heart_rate,
            hrv=request.current_sensor_data.hrv,
            activity_level=request.current_sensor_data.activity_level,
            sleep_stage=request.current_sensor_data.sleep_stage,
            light_exposure=request.current_sensor_data.light_exposure,
            skin_temperature=request.current_sensor_data.skin_temperature
        )

        # Get recent history if available
        recent_history = None
        if request.recent_history:
            recent_history = [
                SensorData(
                    timestamp=datetime.fromisoformat(d.timestamp),
                    user_id=d.user_id,
                    heart_rate=d.heart_rate,
                    hrv=d.hrv,
                    activity_level=d.activity_level,
                    sleep_stage=d.sleep_stage,
                    light_exposure=d.light_exposure,
                    skin_temperature=d.skin_temperature
                )
                for d in request.recent_history
            ]

        # Create a default rhythm profile for assessment
        rhythm_profile = RhythmProfile(
            user_id=request.user_id,
            timestamp=current_data.timestamp,
            circadian_phase=12.0,
            rhythm_amplitude=0.7,
            stability_index=0.8,
            peak_times=["10:00", "15:00"],
            low_energy_windows=["13:00-15:00"],
            sync_score=0.7
        )

        # Assess risk
        risk_assessment = risk_agent.assess_current_risk(
            request.user_id,
            current_data,
            rhythm_profile,
            recent_history
        )

        response = {
            "user_id": request.user_id,
            "timestamp": datetime.now().isoformat(),
            "risk_assessment": risk_assessment.to_dict()
        }

        logger.info(f"Risk assessment completed for user {request.user_id}")

        return response

    except Exception as e:
        logger.error(f"Risk assessment failed for user {request.user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Assessment failed: {str(e)}")


@app.post("/api/v1/score/vitality")
async def score_vitality(request: VitalityAssessmentRequest, background_tasks: BackgroundTasks):
    """
    Calculate comprehensive vitality score.

    Returns vitality score with component breakdown and recommendations.
    """
    logger.info(f"Vitality scoring requested for user {request.user_id}")

    try:
        # Convert sensor data
        sensor_data = [
            SensorData(
                timestamp=datetime.fromisoformat(d.timestamp),
                user_id=d.user_id,
                heart_rate=d.heart_rate,
                hrv=d.hrv,
                activity_level=d.activity_level,
                sleep_stage=d.sleep_stage,
                light_exposure=d.light_exposure,
                skin_temperature=d.skin_temperature
            )
            for d in request.sensor_data
        ]

        # Build rhythm profile first
        rhythm_profile = rhythm_agent.build_rhythm_profile(
            request.user_id,
            sensor_data
        )

        # Get risk assessment
        if sensor_data:
            risk_assessment = risk_agent.assess_current_risk(
                request.user_id,
                sensor_data[-1],
                rhythm_profile,
                sensor_data
            )
        else:
            risk_assessment = None

        # Get historical scores for trend analysis
        historical_scores = []
        if request.include_trends:
            vitality_history = pattern_memory.retrieve_vitality_history(request.user_id, days=7)
            historical_scores = [h['score']['overall'] for h in vitality_history if 'score' in h]

        # Calculate vitality score
        vitality_score = vitality_agent.calculate_vitality_score(
            request.user_id,
            rhythm_profile,
            sensor_data,
            risk_assessment,
            historical_scores
        )

        # Store score in background
        background_tasks.add_task(
            pattern_memory.store_vitality_score,
            request.user_id,
            vitality_score
        )

        response = {
            "user_id": request.user_id,
            "timestamp": datetime.now().isoformat(),
            "vitality_score": vitality_score.to_dict()
        }

        logger.info(f"Vitality scoring completed for user {request.user_id}")

        return response

    except Exception as e:
        logger.error(f"Vitality scoring failed for user {request.user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")


@app.get("/api/v1/user/{user_id}/history/vitality")
async def get_vitality_history(user_id: str, days: int = 30):
    """Get vitality score history for a user."""
    logger.info(f"Vitality history requested for user {user_id}")

    try:
        history = pattern_memory.retrieve_vitality_history(user_id, days)

        return {
            "user_id": user_id,
            "days": days,
            "data_points": len(history),
            "history": history
        }

    except Exception as e:
        logger.error(f"Failed to retrieve vitality history for user {user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.get("/api/v1/user/{user_id}/trends")
async def get_trends(user_id: str, metric: str = "vitality", days: int = 30):
    """Get trend analysis for a user."""
    logger.info(f"Trend analysis requested for user {user_id}, metric: {metric}")

    try:
        trends = pattern_memory.analyze_historical_trends(user_id, metric, days)

        return {
            "user_id": user_id,
            "metric": metric,
            "days": days,
            "trends": trends
        }

    except Exception as e:
        logger.error(f"Failed to analyze trends for user {user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/api/v1/user/{user_id}/profile")
async def get_user_profile(user_id: str):
    """Get comprehensive user profile."""
    logger.info(f"User profile requested for {user_id}")

    try:
        profile = pattern_memory.create_user_profile(user_id, historical_days=30)

        return {
            "user_id": user_id,
            "profile": profile
        }

    except Exception as e:
        logger.error(f"Failed to create user profile for {user_id}", exception=e)
        raise HTTPException(status_code=500, detail=f"Profile creation failed: {str(e)}")


# Run the service
if __name__ == "__main__":
    import uvicorn

    logger.info("Starting Vitality Service...")
    logger.info("Service will be available at http://0.0.0.0:8000")
    logger.info("API documentation at http://0.0.0.0:8000/docs")

    uvicorn.run(
        "vitality_service:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
