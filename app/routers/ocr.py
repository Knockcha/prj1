"""
OCR 엔드포인트
==============
EasyOCR을 사용한 한글/영문 텍스트 인식 API
"""

import time
from io import BytesIO

import numpy as np
from fastapi import APIRouter, File, UploadFile, Query
from PIL import Image

from app.models.manager import model_manager

router = APIRouter()


@router.post("/ocr", summary="한글/영문 OCR", tags=["OCR"])
async def recognize_text(
    file: UploadFile = File(..., description="텍스트를 인식할 이미지 파일"),
    confidence_threshold: float = Query(0.3, ge=0.0, le=1.0, description="인식 신뢰도 임계값"),
):
    """
    이미지를 업로드하면 EasyOCR로 한글/영문 텍스트를 인식하여
    텍스트, 신뢰도, 위치 정보를 반환합니다.
    """
    # 이미지 로드
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)

    # OCR 추론
    start_time = time.time()
    results = model_manager.ocr_reader.readtext(image_np)
    inference_time_ms = (time.time() - start_time) * 1000

    # 결과 필터링 및 구성
    texts = []
    for bbox, text, confidence in results:
        if confidence >= confidence_threshold:
            # bbox: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 형태
            texts.append({
                "text": text,
                "confidence": round(float(confidence), 4),
                "bbox": [[int(p[0]), int(p[1])] for p in bbox],
            })

    return {
        "texts": texts,
        "count": len(texts),
        "total_detected": len(results),
        "inference_time_ms": round(inference_time_ms, 1),
    }
