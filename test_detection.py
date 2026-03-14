"""
GPU 기반 객체 탐지(Object Detection) 테스트 및 시각화 스크립트
===========================================================
경량 객체 탐지 모델(SSDLite)을 사용하여 이미지에서 객체를 탐지하고,
결과를 시각화하여 이미지 파일로 저장합니다.
"""

import os
import time
import urllib.request
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_bounding_boxes
from PIL import Image


# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCORE_THRESHOLD = 0.5  # 이 신뢰도 이상의 예측만 시각화

# 테스트용 이미지 URL (사람과 개가 있는 이미지)
SAMPLE_IMAGE_URL = "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg"
IMAGE_PATH = "sample_detection.jpg"
OUTPUT_PATH = "detection_result.jpg"

def download_file(url, save_path):
    if not os.path.exists(save_path):
        print(f"📥 다운로드 중: {save_path}...")
        urllib.request.urlretrieve(url, save_path)
    return save_path

def main():
    print("=" * 60)
    print(" 🚀 Object Detection Test (SSDLite - MobileNetV3)")
    print("=" * 60)
    print(f"  Device: {DEVICE.upper()}")

    # 1. 이미지 로드
    download_file(SAMPLE_IMAGE_URL, IMAGE_PATH)
    image = Image.open(IMAGE_PATH).convert("RGB")
    image_tensor = to_tensor(image).to(DEVICE)
    # image_tensor는 [C, H, W]이며 값의 범위는 0~1입니다.
    
    # 2. 모델 로드 (SSDLite320 MobileNetV3 Large)
    print("  모델 로딩 중...")
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.to(DEVICE)
    model.eval()

    # COCO 데이터셋 클래스 라벨 가져오기
    categories = weights.meta["categories"]

    # 3. 추론 (Inference)
    print("  객체 탐지 추론 중...")
    start_time = time.time()
    with torch.no_grad():
        # 모델은 리스트 형태의 텐서를 입력으로 받습니다.
        predictions = model([image_tensor])[0]
    inference_time = (time.time() - start_time) * 1000
    print(f"  추론 완료! (소요 시간: {inference_time:.1f} ms)")

    # 4. 결과 필터링 및 시각화 준비
    boxes = predictions["boxes"]
    labels = predictions["labels"]
    scores = predictions["scores"]

    # Score가 임계값 이상인 것만 유지
    mask = scores >= SCORE_THRESHOLD
    filtered_boxes = boxes[mask]
    filtered_labels = labels[mask]
    filtered_scores = scores[mask]

    draw_labels = []
    print("\n  [탐지된 객체]")
    for box, label, score in zip(filtered_boxes, filtered_labels, filtered_scores):
        class_name = categories[label.item()]
        draw_labels.append(f"{class_name}: {score:.2f}")
        print(f"  - {class_name} (신뢰도: {score*100:.1f}%)")

    if len(filtered_boxes) == 0:
        print("  탐지된 객체가 없습니다. SCORE_THRESHOLD를 낮춰보세요.")
        return

    # draw_bounding_boxes는 uint8 (0~255) 텐서를 요구합니다.
    # image_tensor는 0~1 float이므로 변환
    image_uint8 = (image_tensor.cpu() * 255).to(torch.uint8)
    
    # 색상 지정 (탐지된 객체 수만큼 빨간색)
    colors = ["red"] * len(filtered_boxes)
    
    # 바운딩 박스 그리기
    result_image_tensor = draw_bounding_boxes(
        image_uint8,
        filtered_boxes.cpu(),
        labels=draw_labels,
        colors=colors,
        width=3,
        font_size=20 # 참고: 폰트 설정이 없으면 기본 폰트로 작게 보일 수 있음
    )

    # 텐서를 PIL Image로 변환
    # [C, H, W] -> [H, W, C]
    result_image_np = result_image_tensor.permute(1, 2, 0).numpy()
    result_image = Image.fromarray(result_image_np)

    # 5. 결과 저장
    result_image.save(OUTPUT_PATH)
    print(f"\n  ✅ 시각화 완료! 결과 이미지가 저장되었습니다: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
