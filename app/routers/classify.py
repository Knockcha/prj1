"""
이미지 분류 엔드포인트
=====================
MobileNetV3-Large를 사용한 ImageNet 이미지 분류 API
"""

import time
from io import BytesIO

import torch
from fastapi import APIRouter, File, UploadFile, Query
from PIL import Image

from app.models.manager import model_manager

router = APIRouter()


@router.post("/classify", summary="이미지 분류", tags=["분류"])
async def classify_image(
    file: UploadFile = File(..., description="분류할 이미지 파일"),
    top_k: int = Query(5, ge=1, le=20, description="반환할 상위 K개 클래스 수"),
):
    """
    이미지를 업로드하면 MobileNetV3-Large 모델로 분류하여
    상위 K개의 클래스와 확률을 반환합니다.
    """
    # 이미지 로드
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # 전처리
    input_tensor = model_manager.classification_transform(image)
    input_tensor = input_tensor.unsqueeze(0).to(model_manager.device)

    # 추론
    start_time = time.time()
    with torch.no_grad():
        output = model_manager.classification_model(input_tensor)
    inference_time_ms = (time.time() - start_time) * 1000

    # 결과 처리
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_probs, top_indices = torch.topk(probabilities, top_k)

    predictions = []
    labels = model_manager.imagenet_labels
    for i in range(top_k):
        idx = top_indices[i].item()
        prob = top_probs[i].item()
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        predictions.append({
            "rank": i + 1,
            "label": label,
            "probability": round(prob, 6),
        })

    return {
        "predictions": predictions,
        "inference_time_ms": round(inference_time_ms, 1),
    }
