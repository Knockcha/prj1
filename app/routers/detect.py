"""
객체 탐지 엔드포인트
===================
SSDLite320 MobileNetV3를 사용한 COCO 객체 탐지 API
"""

import time
from io import BytesIO

import torch
from fastapi import APIRouter, File, UploadFile, Query
from PIL import Image
from torchvision.transforms.functional import to_tensor

from app.models.manager import model_manager

router = APIRouter()


@router.post("/detect", summary="객체 탐지", tags=["탐지"])
async def detect_objects(
    file: UploadFile = File(..., description="객체를 탐지할 이미지 파일"),
    score_threshold: float = Query(0.5, ge=0.0, le=1.0, description="탐지 신뢰도 임계값"),
):
    """
    이미지를 업로드하면 SSDLite320 모델로 객체를 탐지하여
    바운딩박스, 클래스 이름, 신뢰도를 반환합니다.
    """
    # 이미지 로드
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_tensor = to_tensor(image).to(model_manager.device)

    # 추론
    start_time = time.time()
    with torch.no_grad():
        predictions = model_manager.detection_model([image_tensor])[0]
    inference_time_ms = (time.time() - start_time) * 1000

    # 결과 필터링
    boxes = predictions["boxes"]
    labels = predictions["labels"]
    scores = predictions["scores"]

    mask = scores >= score_threshold
    filtered_boxes = boxes[mask]
    filtered_labels = labels[mask]
    filtered_scores = scores[mask]

    categories = model_manager.coco_categories
    detections = []
    for box, label, score in zip(filtered_boxes, filtered_labels, filtered_scores):
        box_coords = box.cpu().tolist()
        detections.append({
            "class_name": categories[label.item()],
            "confidence": round(score.item(), 4),
            "bbox": {
                "x1": round(box_coords[0], 1),
                "y1": round(box_coords[1], 1),
                "x2": round(box_coords[2], 1),
                "y2": round(box_coords[3], 1),
            },
        })

    return {
        "detections": detections,
        "count": len(detections),
        "inference_time_ms": round(inference_time_ms, 1),
    }
