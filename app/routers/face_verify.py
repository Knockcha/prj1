"""
얼굴 인식 엔드포인트
===================
DeepFace (ArcFace) 를 사용한 동일인물 판별 API
"""

import os
import time
import tempfile
from io import BytesIO

from fastapi import APIRouter, File, UploadFile, Query
from PIL import Image

router = APIRouter()


@router.post("/face-verify", summary="얼굴 인식 (동일인물 판별)", tags=["얼굴 인식"])
async def verify_faces(
    image1: UploadFile = File(..., description="첫 번째 얼굴 이미지"),
    image2: UploadFile = File(..., description="두 번째 얼굴 이미지"),
    model_name: str = Query("ArcFace", description="사용할 모델 (ArcFace, Facenet, VGG-Face 등)"),
    detector_backend: str = Query("retinaface", description="얼굴 탐지 백엔드"),
    distance_metric: str = Query("cosine", description="거리 측정 방식 (cosine, euclidean, euclidean_l2)"),
    threshold: float = Query(None, description="유사도 임계값 (미지정 시 모델 기본값)"),
):
    """
    2장의 얼굴 이미지를 업로드하면 동일 인물인지 판별하고
    유사도 점수를 반환합니다.
    """
    # DeepFace는 파일 경로를 요구하므로 임시 파일로 저장
    tmp_dir = tempfile.mkdtemp()
    tmp_path1 = os.path.join(tmp_dir, "face1.jpg")
    tmp_path2 = os.path.join(tmp_dir, "face2.jpg")

    try:
        # 이미지 저장
        img1_bytes = await image1.read()
        img2_bytes = await image2.read()

        img1 = Image.open(BytesIO(img1_bytes)).convert("RGB")
        img2 = Image.open(BytesIO(img2_bytes)).convert("RGB")
        img1.save(tmp_path1, quality=95)
        img2.save(tmp_path2, quality=95)

        # DeepFace 임포트 (TF 로딩 지연을 위해 여기서 임포트)
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
        from deepface import DeepFace

        # 얼굴 비교
        start_time = time.time()

        try:
            result = DeepFace.verify(
                img1_path=tmp_path1,
                img2_path=tmp_path2,
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=True,
            )
        except Exception:
            # 폴백: opencv 탐지기 시도
            result = DeepFace.verify(
                img1_path=tmp_path1,
                img2_path=tmp_path2,
                model_name=model_name,
                detector_backend="opencv",
                distance_metric=distance_metric,
                enforce_detection=False,
            )
            result["fallback_detector"] = "opencv"

        inference_time_ms = (time.time() - start_time) * 1000

        # 커스텀 임계값 적용
        if threshold is not None:
            result["threshold"] = threshold
            result["verified"] = result["distance"] < threshold

        # 유사도 계산
        if distance_metric == "cosine":
            similarity_pct = (1 - result["distance"]) * 100
        else:
            similarity_pct = max(0, (1 - result["distance"] / 4.0)) * 100

        # 응답 구성
        response = {
            "verified": result.get("verified", False),
            "distance": round(result.get("distance", -1), 6),
            "threshold": round(result.get("threshold", -1), 6),
            "similarity_pct": round(similarity_pct, 2),
            "model": model_name,
            "detector_backend": result.get("fallback_detector", detector_backend),
            "distance_metric": distance_metric,
            "inference_time_ms": round(inference_time_ms, 1),
        }

        # 얼굴 영역 정보
        if "facial_areas" in result:
            response["facial_areas"] = result["facial_areas"]

        return response

    finally:
        # 임시 파일 정리
        for p in [tmp_path1, tmp_path2]:
            if os.path.exists(p):
                os.remove(p)
        if os.path.exists(tmp_dir):
            os.rmdir(tmp_dir)
