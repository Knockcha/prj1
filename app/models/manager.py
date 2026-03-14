"""
모델 매니저 - 딥러닝 모델 로딩 및 캐싱
======================================
서버 시작 시 모든 모델을 미리 로드하고,
각 라우터에서 모델 인스턴스에 접근할 수 있도록 관리합니다.
"""

import os
import json
import time
import urllib.request

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.models.detection import (
    keypointrcnn_resnet50_fpn,
    KeypointRCNN_ResNet50_FPN_Weights,
)

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INPUT_SIZE = 224

IMAGENET_LABELS_URL = (
    "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/"
    "master/imagenet-simple-labels.json"
)

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class ModelManager:
    """딥러닝 모델 싱글톤 매니저"""

    def __init__(self):
        self.device = DEVICE

        # 이미지 분류
        self.classification_model = None
        self.classification_transform = None
        self.imagenet_labels: list[str] = []

        # 객체 탐지
        self.detection_model = None
        self.coco_categories: list[str] = []

        # OCR
        self.ocr_reader = None

        # 포즈 추정
        self.pose_model = None

    # ── 이미지 분류 ─────────────────────────────

    def load_classification_model(self):
        print("  [분류] MobileNetV3-Large 로딩 중...")
        start = time.time()

        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        self.classification_model = models.mobilenet_v3_large(weights=weights)
        self.classification_model.to(self.device)
        self.classification_model.eval()

        # 전처리 파이프라인
        self.classification_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(INPUT_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # ImageNet 라벨
        self.imagenet_labels = self._load_imagenet_labels()

        elapsed = (time.time() - start) * 1000
        print(f"  [분류] 로딩 완료! ({elapsed:.0f} ms)")

    def _load_imagenet_labels(self) -> list[str]:
        cache_dir = os.path.join(os.path.dirname(__file__), "..", "..", ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        labels_path = os.path.join(cache_dir, "imagenet_labels.json")
        try:
            if not os.path.exists(labels_path):
                urllib.request.urlretrieve(IMAGENET_LABELS_URL, labels_path)
            with open(labels_path, "r") as f:
                return json.load(f)
        except Exception:
            return [f"class_{i}" for i in range(1000)]

    # ── 객체 탐지 ─────────────────────────────

    def load_detection_model(self):
        print("  [탐지] SSDLite320 MobileNetV3 로딩 중...")
        start = time.time()

        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        self.detection_model = ssdlite320_mobilenet_v3_large(weights=weights)
        self.detection_model.to(self.device)
        self.detection_model.eval()

        self.coco_categories = weights.meta["categories"]

        elapsed = (time.time() - start) * 1000
        print(f"  [탐지] 로딩 완료! ({elapsed:.0f} ms)")

    # ── OCR ─────────────────────────────

    def load_ocr_reader(self):
        print("  [OCR] EasyOCR Reader 초기화 중 (ko + en)...")
        start = time.time()

        import easyocr
        use_gpu = self.device == "cuda"
        self.ocr_reader = easyocr.Reader(["ko", "en"], gpu=use_gpu)

        elapsed = (time.time() - start) * 1000
        print(f"  [OCR] 로딩 완료! ({elapsed:.0f} ms)")

    # ── 포즈 추정 ─────────────────────────────

    def load_pose_model(self):
        print("  [포즈] Keypoint R-CNN (ResNet50-FPN) 로딩 중...")
        start = time.time()

        weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        self.pose_model = keypointrcnn_resnet50_fpn(weights=weights)
        self.pose_model.to(self.device)
        self.pose_model.eval()

        elapsed = (time.time() - start) * 1000
        print(f"  [포즈] 로딩 완료! ({elapsed:.0f} ms)")

    # ── 전체 로딩 ─────────────────────────────

    def load_all(self):
        """모든 모델을 로드합니다."""
        print("=" * 50)
        print("  🚀 모든 딥러닝 모델 로딩 시작")
        print("=" * 50)
        total_start = time.time()

        self.load_classification_model()
        self.load_detection_model()
        self.load_ocr_reader()
        self.load_pose_model()
        # 얼굴 인식은 DeepFace 내부에서 자동 관리

        total_elapsed = (time.time() - total_start) * 1000
        print("=" * 50)
        print(f"  ✅ 모든 모델 로딩 완료! (총 {total_elapsed:.0f} ms)")
        print(f"  📍 Device: {self.device.upper()}")
        print("=" * 50)


# 전역 매니저 인스턴스
model_manager = ModelManager()
