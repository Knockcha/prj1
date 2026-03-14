"""
GPU 기반 포즈 추정(Pose Estimation) 테스트 및 시각화 스크립트
============================================================
경량 포즈 추정 모델(Keypoint R-CNN)을 사용하여 이미지에서
사람의 관절(keypoint)을 추정하고, 결과를 시각화하여 이미지 파일로 저장합니다.

사용법:
    python test_pose_estimation.py                     # 기본 샘플 이미지 사용
    python test_pose_estimation.py --image photo.jpg   # 사용자 지정 이미지
    python test_pose_estimation.py --threshold 0.3     # 신뢰도 임계값 조정
"""

import os
import sys
import io
import time
import argparse
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torchvision
from torchvision.models.detection import keypointrcnn_resnet50_fpn, KeypointRCNN_ResNet50_FPN_Weights
from torchvision.transforms.functional import to_tensor
from PIL import Image, ImageDraw, ImageFont


# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_SCORE_THRESHOLD = 0.7  # 사람 탐지 신뢰도 임계값
KEYPOINT_THRESHOLD = 0.5       # 개별 키포인트 신뢰도 임계값

# 사람이 포함된 샘플 이미지 URL
SAMPLE_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"
DEFAULT_IMAGE_PATH = "sample_pose.jpg"
OUTPUT_PATH = "pose_result.jpg"

# COCO 17개 키포인트 이름
COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

# 키포인트 색상 매핑 (부위별 색상)
KEYPOINT_COLORS = {
    "nose": "#FF4444",
    "left_eye": "#44FF44", "right_eye": "#44FF44",
    "left_ear": "#4444FF", "right_ear": "#4444FF",
    "left_shoulder": "#FF8800", "right_shoulder": "#FF8800",
    "left_elbow": "#FFFF00", "right_elbow": "#FFFF00",
    "left_wrist": "#FF00FF", "right_wrist": "#FF00FF",
    "left_hip": "#00FFFF", "right_hip": "#00FFFF",
    "left_knee": "#00FF88", "right_knee": "#00FF88",
    "left_ankle": "#8800FF", "right_ankle": "#8800FF",
}

# COCO 포즈 스켈레톤 연결 (0-indexed)
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),       # nose -> eyes
    (1, 3), (2, 4),       # eyes -> ears
    (5, 6),               # shoulder -> shoulder
    (5, 7), (7, 9),       # left shoulder -> elbow -> wrist
    (6, 8), (8, 10),      # right shoulder -> elbow -> wrist
    (5, 11), (6, 12),     # shoulders -> hips
    (11, 12),             # hip -> hip
    (11, 13), (13, 15),   # left hip -> knee -> ankle
    (12, 14), (14, 16),   # right hip -> knee -> ankle
]

# 스켈레톤 연결 색상 (연결선별)
SKELETON_COLORS = [
    "#FF6666", "#FF6666",          # nose-eyes
    "#6666FF", "#6666FF",          # eyes-ears
    "#FFAA00",                     # shoulder-shoulder
    "#00FF00", "#00FF00",          # left arm
    "#00CCFF", "#00CCFF",          # right arm
    "#FF00FF", "#FF00FF",          # shoulders-hips
    "#FFFF00",                     # hip-hip
    "#FF8844", "#FF8844",          # left leg
    "#44FF88", "#44FF88",          # right leg
]

# 사람별 바운딩 박스 색상
PERSON_COLORS = [
    "#FF4444", "#44FF44", "#4488FF", "#FFAA00",
    "#FF44FF", "#44FFFF", "#FF8844", "#8844FF",
]


def download_file(url: str, save_path: str) -> str:
    """파일이 없으면 URL에서 다운로드합니다."""
    if not os.path.exists(save_path):
        print(f"  📥 샘플 이미지 다운로드 중: {save_path}...")
        urllib.request.urlretrieve(url, save_path)
        print(f"  ✅ 다운로드 완료!")
    return save_path


def draw_skeleton(draw: ImageDraw.Draw,
                  keypoints: list,
                  scores: list,
                  kp_threshold: float,
                  person_idx: int):
    """키포인트와 스켈레톤을 그립니다."""
    # 1) 스켈레톤 연결선 그리기
    for conn_idx, (i, j) in enumerate(SKELETON_CONNECTIONS):
        if scores[i] > kp_threshold and scores[j] > kp_threshold:
            x1, y1 = keypoints[i]
            x2, y2 = keypoints[j]
            color = SKELETON_COLORS[conn_idx % len(SKELETON_COLORS)]
            draw.line([(x1, y1), (x2, y2)], fill=color, width=3)

    # 2) 키포인트 원 그리기
    for idx, (kp_name, (x, y), score) in enumerate(
        zip(COCO_KEYPOINT_NAMES, keypoints, scores)
    ):
        if score > kp_threshold:
            radius = 5
            color = KEYPOINT_COLORS.get(kp_name, "#FFFFFF")
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=color, outline="white", width=1
            )


def visualize_pose(image: Image.Image,
                   predictions: dict,
                   score_threshold: float,
                   kp_threshold: float) -> Image.Image:
    """포즈 추정 결과를 이미지 위에 시각화합니다."""
    result = image.copy()
    draw = ImageDraw.Draw(result)

    boxes = predictions["boxes"]
    scores = predictions["scores"]
    keypoints_all = predictions["keypoints"]           # [N, 17, 3]
    keypoints_scores = predictions["keypoints_scores"]  # [N, 17]

    person_count = 0
    for person_idx, (box, score, kps, kps_scores) in enumerate(
        zip(boxes, scores, keypoints_all, keypoints_scores)
    ):
        if score < score_threshold:
            continue

        person_count += 1
        box = box.cpu().numpy()
        kps = kps.cpu().numpy()           # [17, 3]  (x, y, visibility)
        kps_scores = kps_scores.cpu().numpy()  # [17]

        # 바운딩 박스 그리기
        color = PERSON_COLORS[person_idx % len(PERSON_COLORS)]
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # 라벨 표시
        label = f"Person #{person_count} ({score*100:.0f}%)"
        # 라벨 배경
        text_bbox = draw.textbbox((x1, y1 - 18), label)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1 - 18), label, fill="white")

        # 키포인트 좌표 추출
        kp_list = [(kps[i][0], kps[i][1]) for i in range(17)]
        score_list = [kps_scores[i] for i in range(17)]

        # 스켈레톤 및 키포인트 그리기
        draw_skeleton(draw, kp_list, score_list, kp_threshold, person_idx)

    return result, person_count


def print_keypoints_info(predictions: dict, score_threshold: float, kp_threshold: float):
    """탐지된 사람과 키포인트 정보를 콘솔에 출력합니다."""
    scores = predictions["scores"]
    keypoints_scores = predictions["keypoints_scores"]

    person_count = 0
    for person_idx, (score, kps_scores) in enumerate(zip(scores, keypoints_scores)):
        if score < score_threshold:
            continue

        person_count += 1
        kps_scores = kps_scores.cpu().numpy()

        print(f"\n  👤 Person #{person_count} (신뢰도: {score*100:.1f}%)")
        detected_kps = []
        for i, (name, kp_score) in enumerate(zip(COCO_KEYPOINT_NAMES, kps_scores)):
            if kp_score > kp_threshold:
                detected_kps.append(f"{name}({kp_score:.2f})")

        # 한 줄에 4개씩 출력
        line = "     "
        for idx, kp_str in enumerate(detected_kps):
            line += f"{kp_str:<25}"
            if (idx + 1) % 4 == 0:
                print(line)
                line = "     "
        if line.strip():
            print(line)

        print(f"     → 탐지된 키포인트: {len(detected_kps)}/17개")

    return person_count


def parse_args():
    """명령줄 인자를 파싱합니다."""
    parser = argparse.ArgumentParser(
        description="경량 Pose Estimation 테스트 스크립트 (Keypoint R-CNN)"
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="테스트할 이미지 경로 (미지정 시 샘플 이미지 다운로드)"
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_SCORE_THRESHOLD,
        help=f"사람 탐지 신뢰도 임계값 (기본값: {DEFAULT_SCORE_THRESHOLD})"
    )
    parser.add_argument(
        "--kp-threshold", type=float, default=KEYPOINT_THRESHOLD,
        help=f"키포인트 신뢰도 임계값 (기본값: {KEYPOINT_THRESHOLD})"
    )
    parser.add_argument(
        "--output", type=str, default=OUTPUT_PATH,
        help=f"결과 이미지 저장 경로 (기본값: {OUTPUT_PATH})"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print(" 🦴 Pose Estimation Test (Keypoint R-CNN - ResNet50-FPN)")
    print("=" * 60)
    print(f"  Device        : {DEVICE.upper()}")
    if DEVICE == "cuda":
        print(f"  GPU           : {torch.cuda.get_device_name(0)}")
    print(f"  PyTorch       : {torch.__version__}")
    print(f"  Torchvision   : {torchvision.__version__}")
    print(f"  사람 임계값   : {args.threshold}")
    print(f"  키포인트 임계값: {args.kp_threshold}")

    # ─────────────────────────────────────────
    # 1. 이미지 로드
    # ─────────────────────────────────────────
    if args.image:
        if not os.path.exists(args.image):
            print(f"\n  ❌ 이미지를 찾을 수 없습니다: {args.image}")
            sys.exit(1)
        image_path = args.image
        print(f"\n  📂 사용자 이미지 로드: {image_path}")
    else:
        image_path = download_file(SAMPLE_IMAGE_URL, DEFAULT_IMAGE_PATH)
        print(f"\n  📂 샘플 이미지 사용: {image_path}")

    image = Image.open(image_path).convert("RGB")
    print(f"  이미지 크기   : {image.size[0]} x {image.size[1]}")

    image_tensor = to_tensor(image).to(DEVICE)

    # ─────────────────────────────────────────
    # 2. 모델 로드
    # ─────────────────────────────────────────
    print("\n  ⏳ 모델 로딩 중 (Keypoint R-CNN)...")
    load_start = time.time()

    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    model = keypointrcnn_resnet50_fpn(weights=weights)
    model.to(DEVICE)
    model.eval()

    load_time = (time.time() - load_start) * 1000
    print(f"  ✅ 모델 로딩 완료! ({load_time:.0f} ms)")

    # ─────────────────────────────────────────
    # 3. 추론 (Inference)
    # ─────────────────────────────────────────
    print("\n  🔍 포즈 추정 추론 중...")

    # GPU 워밍업 (첫 추론은 느릴 수 있음)
    if DEVICE == "cuda":
        with torch.no_grad():
            _ = model([image_tensor])
        torch.cuda.synchronize()
        print("  (GPU 워밍업 완료)")

    start_time = time.time()
    with torch.no_grad():
        predictions = model([image_tensor])[0]

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    inference_time = (time.time() - start_time) * 1000
    print(f"  ✅ 추론 완료! (소요 시간: {inference_time:.1f} ms)")

    # ─────────────────────────────────────────
    # 4. 결과 출력
    # ─────────────────────────────────────────
    total_detected = (predictions["scores"] >= args.threshold).sum().item()
    print(f"\n  📊 탐지 결과: {int(total_detected)}명의 사람 탐지됨")
    print("-" * 60)

    if total_detected == 0:
        print("  ⚠️ 탐지된 사람이 없습니다.")
        print(f"     → --threshold 값({args.threshold})을 낮춰보세요.")
        return

    # 키포인트 정보 출력
    person_count = print_keypoints_info(predictions, args.threshold, args.kp_threshold)

    # ─────────────────────────────────────────
    # 5. 시각화 및 저장
    # ─────────────────────────────────────────
    print(f"\n  🎨 시각화 중...")
    result_image, _ = visualize_pose(image, predictions, args.threshold, args.kp_threshold)

    result_image.save(args.output, quality=95)
    print(f"  ✅ 결과 이미지 저장 완료: {args.output}")
    print(f"\n  📏 결과 이미지 크기: {result_image.size[0]} x {result_image.size[1]}")
    print("=" * 60)
    print(f"  🎉 포즈 추정 테스트 완료!")
    print("=" * 60)


if __name__ == "__main__":
    main()
