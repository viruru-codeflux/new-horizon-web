import uuid
import json
import logging
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, Request
from api.middleware.auth import RequireUser
from api.database.crud import create_analysis, get_analysis as crud_get_analysis
from api.database.session import get_db

logger = logging.getLogger("dermai.api.analysis")

router = APIRouter(prefix="/analyze", tags=["analysis"])

# Check if torch is available at module load time
_TORCH_AVAILABLE = False
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    logger.warning("PyTorch not installed — /analyze will use DEMO mode with mock predictions")


@router.post("")
async def analyze_image(
    request: Request,
    image: UploadFile = File(...),
    metadata: str = Form(default="{}"),
    user=Depends(RequireUser),
    db=Depends(get_db),
):
    # Validate file
    if image.content_type not in ["image/jpeg","image/png","image/webp","image/heic"]:
        raise HTTPException(422, f"Unsupported format: {image.content_type}")
    content = await image.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(422, "Image too large. Maximum 10MB.")

    analysis_id = str(uuid.uuid4())

    # ── Resolve Active Inference Engine ──────────────────────
    from api.dependencies import get_inference_service
    from api.services.storage import SupabaseStorageService
    
    inference = get_inference_service()

    if inference is not None:
        # Real inference path (either PyTorch or Keras Ensemble)
        storage = SupabaseStorageService()
        image_url = storage.upload_image(content, f"skin-images/{user['id']}/{analysis_id}.jpg")

        # Run inference
        try:
            if hasattr(inference, "predict"):
                # Keras Ensemble or custom engine with synchronous predict
                result_obj = inference.predict(content, json.loads(metadata), analysis_id)
                result_dict = result_obj.__dict__ if hasattr(result_obj, "__dict__") else result_obj
            else:
                # PyTorch async engine
                result_dict = await inference.run_inference(content)
            
            # Ensure identifiers and asset URLs are properly embedded
            result_dict["id"] = analysis_id
            result_dict["analysis_id"] = analysis_id
            result_dict["image_url"] = image_url
        except Exception as e:
            logger.error(f"Inference execution failed: {e}")
            raise HTTPException(422, f"Inference failed: {str(e)}")

        # Save to DB
        primary_pred = result_dict.get('primary_prediction') or (result_dict.get('top_predictions', [{}])[0] if result_dict.get('top_predictions') else {})
        create_analysis(db,
            id=analysis_id,
            user_id=user['id'],
            image_url=image_url,
            predictions_json=result_dict,
            top_prediction=primary_pred.get('disease') or primary_pred.get('class_name', 'Unknown'),
            confidence=primary_pred.get('probability', 0.0),
            risk_level=result_dict.get('risk_level') or primary_pred.get('risk_category') or 'UNKNOWN'
        )

        return result_dict
    else:
        # ── Demo / mock inference path ──────────────────────
        from api.services.mock_inference import MockEnsembleInferenceService
        from api.services.storage import SupabaseStorageService

        # Upload to Supabase Storage in demo mode if possible
        image_url = None
        try:
            storage = SupabaseStorageService()
            image_url = storage.upload_image(content, f"skin-images/{user['id']}/{analysis_id}.jpg")
        except Exception as e:
            logger.warning(f"Failed to upload image in demo mode: {e}")

        mock = MockEnsembleInferenceService()
        result = mock.predict(content, json.loads(metadata), analysis_id)
        
        # Set analysis_id and image_url attributes on result for serialization
        result.id = analysis_id
        result.analysis_id = analysis_id
        result.image_url = image_url

        # Save to DB with demo marker
        try:
            create_analysis(db,
                id=analysis_id,
                user_id=user['id'],
                image_url=image_url,
                predictions_json=result.__dict__,
                top_prediction=result.primary_prediction.get('disease') or result.primary_prediction.get('class_name', 'Unknown'),
                confidence=result.primary_prediction.get('probability', 0.0),
                risk_level=result.risk_level
            )
        except Exception as e:
            logger.warning(f"DB save failed in demo mode: {e}")

        return result.__dict__


@router.get("/{analysis_id}")
async def get_analysis_by_id(analysis_id: str, user=Depends(RequireUser), db=Depends(get_db)):
    record = crud_get_analysis(db, analysis_id)
    if not record or record.user_id != user['id']:
        raise HTTPException(404, "Analysis not found")
    return record
