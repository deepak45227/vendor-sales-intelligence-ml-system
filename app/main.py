from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.services.predictor import InvoiceFlagPredictor


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.api_title,
        description=settings.api_description,
        version=settings.api_version,
    )

    app.state.model_path = settings.model_path
    app.state.predictor = InvoiceFlagPredictor(settings.model_path)
    app.include_router(router)
    return app


app = create_app()

