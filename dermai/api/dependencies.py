"""DermAI API — FastAPI Dependencies."""
from __future__ import annotations
from functools import lru_cache
from api.config import settings
from api.services.cache import CacheService
from api.services.inference import ModelLoader, InferenceService
from api.services.preprocessing import PreprocessingService
from api.services.report_gen import ReportGenerator, ReportStorage
from api.database.session import get_db

@lru_cache()
def get_cache() -> CacheService:
    return CacheService(redis_url=settings.redis_url, ttl=settings.cache_ttl)

@lru_cache()
def get_keras_ensemble_service() -> KerasEnsembleInferenceService | None:
    try:
        from api.services.keras_ensemble_inference import KerasEnsembleInferenceService
        service = KerasEnsembleInferenceService()
        service.load_models()
        return service
    except Exception as e:
        import logging
        logging.getLogger("dermai.api").warning(f"Keras ensemble loading failed: {e}")
        return None

@lru_cache()
def get_model_loader() -> ModelLoader | None:
    try:
        loader = ModelLoader()
        loader.load_from_config(settings.model_checkpoint, settings.model_name,
                                settings.num_classes, settings.device)
        loader.warm_up()
        return loader
    except Exception as e:
        import logging
        logging.getLogger("dermai.api").warning(f"Model loading failed: {e}")
        return None

@lru_cache()
def get_preprocessor() -> PreprocessingService:
    return PreprocessingService(img_size=settings.img_size)

@lru_cache()
def get_inference_service() -> InferenceService | KerasEnsembleInferenceService | None:
    # Prefer Keras Ensemble Service using real .keras/.h5 models
    keras_service = get_keras_ensemble_service()
    if keras_service is not None and keras_service.health_check():
        return keras_service
        
    loader = get_model_loader()
    if loader is None:
        return None
    return InferenceService(loader, get_cache(), get_preprocessor())

@lru_cache()
def get_report_generator() -> ReportGenerator:
    return ReportGenerator()

@lru_cache()
def get_report_storage() -> ReportStorage:
    return ReportStorage(settings.report_dir)
