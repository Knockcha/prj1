"""
GPU 기반 한글 OCR(Optical Character Recognition) 테스트 및 시각화 스크립트
=======================================================================
EasyOCR을 사용하여 이미지에서 한글/영문 텍스트를 인식하고,
결과를 시각화하여 이미지 파일로 저장합니다.

테스트용 한글 이미지를 Pillow로 직접 생성하여 사용합니다.
"""

import os
import sys
import io
import time

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import easyocr
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.3  # 이 신뢰도 이상의 결과만 표시
GPU_ENABLED = True          # GPU 사용 여부 (없으면 자동으로 CPU 폴백)

IMAGE_PATH = "sample_ocr.png"
OUTPUT_PATH = "ocr_result.jpg"


def get_korean_font(size=20):
    """시스템에서 한글 폰트를 찾아 반환합니다."""
    font_paths = [
        "C:/Windows/Fonts/malgun.ttf",      # 맑은 고딕
        "C:/Windows/Fonts/malgunbd.ttf",     # 맑은 고딕 Bold
        "C:/Windows/Fonts/gulim.ttc",        # 굴림
        "C:/Windows/Fonts/batang.ttc",       # 바탕
        "C:/Windows/Fonts/NanumGothic.ttf",  # 나눔고딕
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    print("  ⚠️  한글 폰트를 찾지 못했습니다. 기본 폰트를 사용합니다.")
    return ImageFont.load_default()


def create_korean_test_image(save_path):
    """한글 텍스트가 포함된 테스트 이미지를 생성합니다."""
    print("  🖼️  한글 테스트 이미지를 생성합니다...")

    # 이미지 크기 및 배경
    width, height = 800, 600
    image = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(image)

    # 폰트 로드
    font_large = get_korean_font(size=48)
    font_medium = get_korean_font(size=32)
    font_small = get_korean_font(size=24)

    # 제목 영역 배경 (진한 파란색)
    draw.rectangle([0, 0, width, 90], fill=(30, 60, 120))
    draw.text((30, 20), "한글 OCR 테스트", fill=(255, 255, 255), font=font_large)

    # 본문 텍스트들 (다양한 크기와 위치)
    texts = [
        ((50, 120), "인공지능과 딥러닝 기술", font_medium, (30, 30, 30)),
        ((50, 175), "대한민국 서울특별시", font_medium, (50, 50, 150)),
        ((50, 240), "Python 프로그래밍 언어", font_small, (0, 100, 0)),
        ((50, 290), "자연어 처리 Natural Language Processing", font_small, (100, 50, 0)),
        ((50, 345), "광학 문자 인식 OCR", font_medium, (150, 30, 30)),
        ((50, 410), "2026년 3월 14일 금요일", font_small, (80, 80, 80)),
        ((50, 460), "EasyOCR 한국어 인식 테스트", font_medium, (0, 80, 120)),
    ]

    for pos, text, font, color in texts:
        draw.text(pos, text, fill=color, font=font)

    # 하단 안내 문구 배경
    draw.rectangle([0, height - 60, width, height], fill=(40, 40, 40))
    draw.text((30, height - 45), "이 이미지는 OCR 테스트를 위해 자동 생성되었습니다.", 
              fill=(200, 200, 200), font=font_small)

    image.save(save_path, quality=95)
    print(f"  ✅ 테스트 이미지 생성 완료: {save_path} ({width}x{height})")
    return save_path


def draw_ocr_results(image, results, confidence_threshold):
    """OCR 결과를 이미지 위에 시각화합니다."""
    draw = ImageDraw.Draw(image)
    label_font = get_korean_font(size=16)

    # 색상 팔레트 (여러 텍스트 영역을 구분하기 위해)
    colors = [
        (255, 50, 50),    # 빨강
        (50, 200, 50),    # 초록
        (50, 100, 255),   # 파랑
        (255, 200, 0),    # 노랑
        (200, 50, 255),   # 보라
        (0, 200, 200),    # 시안
        (255, 130, 0),    # 주황
    ]

    filtered_results = []
    for bbox, text, confidence in results:
        if confidence >= confidence_threshold:
            filtered_results.append((bbox, text, confidence))

    for idx, (bbox, text, confidence) in enumerate(filtered_results):
        color = colors[idx % len(colors)]

        # 바운딩 박스 좌표 추출 (EasyOCR은 4개의 꼭짓점 반환)
        pts = [(int(p[0]), int(p[1])) for p in bbox]

        # 바운딩 박스 그리기 (사각형)
        for i in range(4):
            draw.line([pts[i], pts[(i + 1) % 4]], fill=color, width=3)

        # 텍스트 레이블 배경 (가독성을 위해)
        label = f"{text} ({confidence*100:.1f}%)"
        label_x, label_y = pts[0][0], pts[0][1] - 25
        if label_y < 0:
            label_y = pts[2][1] + 5

        # 레이블 배경 크기 계산
        label_bbox = label_font.getbbox(label)
        label_w = label_bbox[2] - label_bbox[0] + 8
        label_h = label_bbox[3] - label_bbox[1] + 6

        draw.rectangle(
            [label_x, label_y, label_x + label_w, label_y + label_h],
            fill=color
        )
        draw.text((label_x + 4, label_y + 2), label, fill=(255, 255, 255), font=label_font)

    return image, filtered_results


def main():
    print("=" * 60)
    print(" 🔤 Korean OCR Test (EasyOCR)")
    print("=" * 60)

    # GPU 상태 확인
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  Device: GPU ({gpu_name})")
        else:
            print("  Device: CPU")
    except ImportError:
        gpu_available = False
        print("  Device: CPU (PyTorch를 찾을 수 없음)")

    use_gpu = GPU_ENABLED and gpu_available

    # 1. 한글 테스트 이미지 생성
    print(f"\n[1/4] 이미지 준비")
    if not os.path.exists(IMAGE_PATH):
        create_korean_test_image(IMAGE_PATH)
    else:
        print(f"  📁 기존 파일 사용: {IMAGE_PATH}")

    image = Image.open(IMAGE_PATH).convert("RGB")
    w, h = image.size
    print(f"  이미지 크기: {w} x {h}")

    # 2. EasyOCR Reader 초기화
    print(f"\n[2/4] EasyOCR Reader 초기화 (한국어 + 영어)")
    print(f"  GPU 사용: {'예' if use_gpu else '아니오'}")
    start_init = time.time()
    reader = easyocr.Reader(['ko', 'en'], gpu=use_gpu)
    init_time = (time.time() - start_init) * 1000
    print(f"  Reader 초기화 완료! (소요 시간: {init_time:.0f} ms)")

    # 3. OCR 추론
    print(f"\n[3/4] OCR 추론 중...")
    start_time = time.time()
    results = reader.readtext(IMAGE_PATH)
    inference_time = (time.time() - start_time) * 1000
    print(f"  추론 완료! (소요 시간: {inference_time:.1f} ms)")
    print(f"  전체 탐지된 텍스트 영역: {len(results)}개")

    # 결과 출력
    print(f"\n  [인식된 텍스트] (신뢰도 >= {CONFIDENCE_THRESHOLD*100:.0f}%)")
    print("  " + "-" * 50)
    filtered_count = 0
    for bbox, text, confidence in results:
        if confidence >= CONFIDENCE_THRESHOLD:
            filtered_count += 1
            print(f"  {filtered_count}. \"{text}\" (신뢰도: {confidence*100:.1f}%)")

    if filtered_count == 0:
        print("  ⚠️  인식된 텍스트가 없습니다. CONFIDENCE_THRESHOLD를 낮춰보세요.")

    # 4. 시각화 및 저장
    print(f"\n[4/4] 결과 시각화 및 저장")
    result_image, filtered_results = draw_ocr_results(
        image.copy(), results, CONFIDENCE_THRESHOLD
    )
    result_image.save(OUTPUT_PATH, quality=95)
    print(f"  ✅ 시각화 완료! 결과 이미지가 저장되었습니다: {OUTPUT_PATH}")
    print(f"  📊 총 {filtered_count}개의 텍스트 인식 (전체 {len(results)}개 영역 중)")

    print("\n" + "=" * 60)
    print(" 🎉 OCR 테스트 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
