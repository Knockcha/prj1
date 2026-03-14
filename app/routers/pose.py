"""
포즈 추정 엔드포인트
===================
Keypoint R-CNN (ResNet50-FPN) 을 사용한 인체 포즈 추정 API
"""

import time
from io import BytesIO

import torch
from fastapi import APIRouter, File, UploadFile, Query
from PIL import Image
from torchvision.transforms.functional import to_tensor

from app.models.manager import model_manager, COCO_KEYPOINT_NAMES

router = APIRouter()


@router.post("/pose", summary="포즈 추정", tags=["포즈 추정"])
async def estimate_pose(
    file: UploadFile = File(..., description="포즈를 추정할 이미지 파일"),
    score_threshold: float = Query(0.7, ge=0.0, le=1.0, description="사람 탐지 신뢰도 임계값"),
    keypoint_threshold: float = Query(0.5, ge=0.0, le=1.0, description="키포인트 신뢰도 임계값"),
):
    """
    이미지를 업로드하면 Keypoint R-CNN 모델로 사람의 포즈를 추정하여
    바운딩박스, 키포인트 좌표 및 신뢰도를 반환합니다.
    """
    # 이미지 로드
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_tensor = to_tensor(image).to(model_manager.device)

    # 추론
    start_time = time.time()
    with torch.no_grad():
        predictions = model_manager.pose_model([image_tensor])[0]
    inference_time_ms = (time.time() - start_time) * 1000

    # 결과 구성
    boxes = predictions["boxes"]
    scores = predictions["scores"]
    keypoints_all = predictions["keypoints"]          # [N, 17, 3]
    keypoints_scores = predictions["keypoints_scores"]  # [N, 17]

    persons = []
    for person_idx, (box, score, kps, kps_scores) in enumerate(
        zip(boxes, scores, keypoints_all, keypoints_scores)
    ):
        if score.item() < score_threshold:
            continue

        box_coords = box.cpu().tolist()
        kps_np = kps.cpu().numpy()
        kps_scores_np = kps_scores.cpu().numpy()

        # 키포인트 구성
        keypoints = {}
        detected_count = 0
        for i, name in enumerate(COCO_KEYPOINT_NAMES):
            kp_score = float(kps_scores_np[i])
            if kp_score > keypoint_threshold:
                detected_count += 1
                keypoints[name] = {
                    "x": round(float(kps_np[i][0]), 1),
                    "y": round(float(kps_np[i][1]), 1),
                    "score": round(kp_score, 4),
                }

        persons.append({
            "confidence": round(score.item(), 4),
            "bbox": {
                "x1": round(box_coords[0], 1),
                "y1": round(box_coords[1], 1),
                "x2": round(box_coords[2], 1),
                "y2": round(box_coords[3], 1),
            },
            "keypoints": keypoints,
            "detected_keypoints": f"{detected_count}/17",
        })

    return {
        "persons": persons,
        "person_count": len(persons),
        "inference_time_ms": round(inference_time_ms, 1),
    }
