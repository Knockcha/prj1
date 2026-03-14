"""
FastAPI 딥러닝 API 서버
======================
5개의 딥러닝 모델을 각각의 엔드포인트로 제공하는 API 서버입니다.

엔드포인트:
  POST /classify      - 이미지 분류 (MobileNetV3-Large)
  POST /detect        - 객체 탐지 (SSDLite320)
  POST /face-verify   - 얼굴 인식 (DeepFace/ArcFace)
  POST /ocr           - 한글/영문 OCR (EasyOCR)
  POST /pose          - 포즈 추정 (Keypoint R-CNN)
  GET  /health        - 서버 상태 확인
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.models.manager import model_manager
from app.routers import classify, detect, face_verify, ocr, pose, frontend, smart_doc


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작/종료 시 모델 로딩/언로딩을 관리합니다."""
    # 시작: 모든 모델 사전 로딩
    model_manager.load_all()
    yield
    # 종료: 필요 시 정리 작업


app = FastAPI(
    title="딥러닝 API 서버",
    description=(
        "5개의 딥러닝 모델을 제공하는 통합 API 서버입니다.\n\n"
        "- **이미지 분류**: MobileNetV3-Large (ImageNet)\n"
        "- **객체 탐지**: SSDLite320 MobileNetV3 (COCO)\n"
        "- **얼굴 인식**: DeepFace / ArcFace\n"
        "- **OCR**: EasyOCR (한국어 + 영어)\n"
        "- **포즈 추정**: Keypoint R-CNN (COCO 17 keypoints)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# 라우터 등록
app.include_router(classify.router)
app.include_router(detect.router)
app.include_router(face_verify.router)
app.include_router(ocr.router)
app.include_router(pose.router)
app.include_router(frontend.router)
app.include_router(smart_doc.router)


@app.get("/health", summary="서버 상태 확인", tags=["시스템"])
async def health_check():
    """서버 및 모델 로딩 상태를 확인합니다."""
    return {
        "status": "ok",
        "device": model_manager.device,
        "models": {
            "classification": model_manager.classification_model is not None,
            "detection": model_manager.detection_model is not None,
            "ocr": model_manager.ocr_reader is not None,
            "pose": model_manager.pose_model is not None,
            "face_recognition": "DeepFace (on-demand)",
        },
    }
