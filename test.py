"""
GPU 기반 경량 이미지 분류 모델 벤치마크 테스트 스크립트
=======================================================
대표적인 경량 이미지 분류 모델들의 성능을 GPU에서 측정합니다.

테스트 모델:
  1. MobileNetV2       - 모바일/엣지 디바이스 최적화 모델
  2. MobileNetV3-Small - MobileNetV2 후속, 초경량 버전
  3. MobileNetV3-Large - MobileNetV2 후속, 고성능 버전
  4. EfficientNet-B0   - NAS 기반 효율적 아키텍처
  5. ShuffleNetV2      - 채널 셔플 기반 경량 모델
  6. SqueezeNet 1.1    - Fire 모듈 기반 초경량 모델
  7. ResNet-18         - 잔차 학습 기반 경량 모델 (비교 기준)

측정 항목:
  - 모델 파라미터 수 (M)
  - 모델 크기 (MB)
  - GPU 추론 시간 (ms) - Warm-up 후 평균
  - GPU 처리량 (images/sec)
  - Top-1 / Top-5 정확도 (샘플 이미지 기준)
  - GPU 메모리 사용량 (MB)
"""

import os
import sys
import io
import time
import json
import urllib.request
from collections import OrderedDict

# Windows cp949 인코딩 문제 해결
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
BATCH_SIZE = 1          # 추론 배치 크기
WARMUP_RUNS = 20        # 워밍업 횟수
BENCHMARK_RUNS = 100    # 벤치마크 측정 횟수
INPUT_SIZE = 224        # 입력 이미지 크기
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ImageNet 클래스 라벨 URL
IMAGENET_LABELS_URL = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
# 샘플 이미지 URL (고양이 이미지)
SAMPLE_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"

# ─────────────────────────────────────────────
# 유틸리티 함수
# ─────────────────────────────────────────────

def print_header(text: str, char: str = "=", width: int = 70):
    """섹션 헤더 출력"""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_separator(char: str = "-", width: int = 70):
    """구분선 출력"""
    print(char * width)


def format_number(num: float, precision: int = 2) -> str:
    """숫자 포맷팅"""
    return f"{num:,.{precision}f}"


def get_model_size_mb(model: nn.Module) -> float:
    """모델 크기를 MB 단위로 반환"""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def count_parameters(model: nn.Module) -> int:
    """학습 가능한 파라미터 수 반환"""
    return sum(p.numel() for p in model.parameters())


def download_file(url: str, save_path: str) -> str:
    """URL에서 파일 다운로드"""
    if os.path.exists(save_path):
        return save_path
    print(f"  [Download] {os.path.basename(save_path)}...")
    urllib.request.urlretrieve(url, save_path)
    return save_path


def load_imagenet_labels(cache_dir: str) -> list:
    """ImageNet 클래스 라벨 로드"""
    labels_path = os.path.join(cache_dir, "imagenet_labels.json")
    try:
        download_file(IMAGENET_LABELS_URL, labels_path)
        with open(labels_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"  [WARN] Label download failed ({e}), using indices")
        return [f"class_{i}" for i in range(1000)]


def load_sample_image(cache_dir: str) -> Image.Image:
    """샘플 이미지 로드 (다운로드 실패 시 랜덤 이미지 생성)"""
    img_path = os.path.join(cache_dir, "sample_image.jpg")
    try:
        download_file(SAMPLE_IMAGE_URL, img_path)
        img = Image.open(img_path).convert("RGB")
        print(f"  [OK] Sample image loaded: {img.size}")
        return img
    except Exception as e:
        print(f"  [WARN] Image download failed ({e}), generating random image")
        import numpy as np
        random_img = np.random.randint(0, 255, (INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        return Image.fromarray(random_img)


def get_preprocessing_transform() -> transforms.Compose:
    """ImageNet 표준 전처리 파이프라인"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ─────────────────────────────────────────────
# 모델 정의
# ─────────────────────────────────────────────

def get_model_configs() -> OrderedDict:
    """테스트할 모델 설정 반환"""
    configs = OrderedDict()

    configs["MobileNetV2"] = {
        "constructor": models.mobilenet_v2,
        "weights": models.MobileNet_V2_Weights.IMAGENET1K_V1,
        "description": "Mobile/Edge optimized, Inverted Residual",
    }
    configs["MobileNetV3-Small"] = {
        "constructor": models.mobilenet_v3_small,
        "weights": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "description": "Ultra-lightweight mobile, NAS + NetAdapt",
    }
    configs["MobileNetV3-Large"] = {
        "constructor": models.mobilenet_v3_large,
        "weights": models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        "description": "High-perf mobile, SE blocks included",
    }
    configs["EfficientNet-B0"] = {
        "constructor": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "description": "NAS-based, Compound Scaling strategy",
    }
    configs["ShuffleNetV2-x1.0"] = {
        "constructor": models.shufflenet_v2_x1_0,
        "weights": models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
        "description": "Channel Shuffle, Memory Access optimized",
    }
    configs["SqueezeNet 1.1"] = {
        "constructor": models.squeezenet1_1,
        "weights": models.SqueezeNet1_1_Weights.IMAGENET1K_V1,
        "description": "Fire module, AlexNet accuracy / 50x smaller",
    }
    configs["ResNet-18"] = {
        "constructor": models.resnet18,
        "weights": models.ResNet18_Weights.IMAGENET1K_V1,
        "description": "Residual Learning baseline, 18 layers",
    }

    return configs


# ─────────────────────────────────────────────
# 벤치마크 함수
# ─────────────────────────────────────────────

@torch.no_grad()
def benchmark_inference(model: nn.Module, input_tensor: torch.Tensor) -> dict:
    """
    GPU 추론 성능 벤치마크
    - CUDA 이벤트를 사용한 정확한 GPU 시간 측정
    - Warm-up 후 측정하여 안정적인 결과 확보
    """
    model.eval()

    # GPU 메모리 초기화 및 측정
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # Warm-up
    for _ in range(WARMUP_RUNS):
        _ = model(input_tensor)

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    # 벤치마크 측정 (CUDA Event 사용)
    timings = []

    if DEVICE == "cuda":
        for _ in range(BENCHMARK_RUNS):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            _ = model(input_tensor)
            end_event.record()

            torch.cuda.synchronize()
            timings.append(start_event.elapsed_time(end_event))  # ms
    else:
        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()
            _ = model(input_tensor)
            end = time.perf_counter()
            timings.append((end - start) * 1000)  # ms

    avg_time = sum(timings) / len(timings)
    min_time = min(timings)
    max_time = max(timings)
    std_time = (sum((t - avg_time) ** 2 for t in timings) / len(timings)) ** 0.5

    # GPU 메모리 사용량
    gpu_memory_mb = 0
    if DEVICE == "cuda":
        gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "avg_time_ms": avg_time,
        "min_time_ms": min_time,
        "max_time_ms": max_time,
        "std_time_ms": std_time,
        "throughput": (1000.0 / avg_time) * BATCH_SIZE,
        "gpu_memory_mb": gpu_memory_mb,
    }


@torch.no_grad()
def predict_image(model: nn.Module, input_tensor: torch.Tensor, labels: list, top_k: int = 5) -> list:
    """이미지 분류 예측 결과 반환"""
    model.eval()
    output = model(input_tensor)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_probs, top_indices = torch.topk(probabilities, top_k)

    results = []
    for i in range(top_k):
        idx = top_indices[i].item()
        prob = top_probs[i].item()
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        results.append({"rank": i + 1, "label": label, "probability": prob, "index": idx})

    return results


# ─────────────────────────────────────────────
# 메인 실행
# ─────────────────────────────────────────────

def main():
    print_header("[GPU] Lightweight Image Classification Model Benchmark", "=")

    # -- 1. 환경 정보 --
    print_header("[1] Environment Info", "-")
    print(f"  Python     : {sys.version.split()[0]}")
    print(f"  PyTorch    : {torch.__version__}")
    print(f"  Device     : {DEVICE.upper()}")
    if DEVICE == "cuda":
        print(f"  GPU        : {torch.cuda.get_device_name(0)}")
        print(f"  CUDA       : {torch.version.cuda}")
        gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  GPU Memory : {gpu_mem_total:.1f} GB")
    print(f"  Batch Size : {BATCH_SIZE}")
    print(f"  Input Size : {INPUT_SIZE}x{INPUT_SIZE}")
    print(f"  Warm-up    : {WARMUP_RUNS} runs")
    print(f"  Benchmark  : {BENCHMARK_RUNS} runs")

    # -- 2. 리소스 준비 --
    print_header("[2] Preparing Resources", "-")
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    labels = load_imagenet_labels(cache_dir)
    sample_image = load_sample_image(cache_dir)
    transform = get_preprocessing_transform()
    input_tensor = transform(sample_image).unsqueeze(0).to(DEVICE)

    print(f"  Input tensor shape : {list(input_tensor.shape)}")
    print(f"  ImageNet labels    : {len(labels)}")

    # -- 3. 모델 로드 및 벤치마크 --
    print_header("[3] Running Model Benchmarks", "-")

    model_configs = get_model_configs()
    results = OrderedDict()

    for i, (name, config) in enumerate(model_configs.items(), 1):
        print(f"\n  [{i}/{len(model_configs)}] {name}")
        print(f"       -> {config['description']}")

        # 모델 로드
        print(f"       -> Loading model (pretrained weights)...")
        load_start = time.time()
        model = config["constructor"](weights=config["weights"])
        model = model.to(DEVICE)
        model.eval()
        load_time = time.time() - load_start

        # 모델 정보
        param_count = count_parameters(model)
        model_size = get_model_size_mb(model)

        print(f"       -> Params: {format_number(param_count / 1e6)}M | Size: {format_number(model_size)}MB | Load: {load_time:.1f}s")

        # 추론 벤치마크
        print(f"       -> Benchmarking ({WARMUP_RUNS} warmup + {BENCHMARK_RUNS} runs)...")
        bench = benchmark_inference(model, input_tensor)

        print(f"       -> Avg inference: {format_number(bench['avg_time_ms'])}ms | Throughput: {format_number(bench['throughput'], 1)} img/s")

        # 분류 예측
        predictions = predict_image(model, input_tensor, labels)
        top1 = predictions[0]
        print(f"       -> Top-1: {top1['label']} ({top1['probability']*100:.1f}%)")

        # 결과 저장
        results[name] = {
            "parameters_m": param_count / 1e6,
            "model_size_mb": model_size,
            "load_time_s": load_time,
            "benchmark": bench,
            "predictions": predictions,
        }

        # GPU 메모리 정리
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # -- 4. 결과 요약 테이블 --
    print_header("[4] Benchmark Results Summary", "=")

    # 테이블 헤더
    header = f"{'Model':<22} {'Params(M)':>10} {'Size(MB)':>9} {'Infer(ms)':>10} {'Throughput':>13} {'GPU Mem(MB)':>12} {'Top-1 Prediction':>20}"
    print(header)
    print_separator("-", len(header) + 5)

    for name, result in results.items():
        bench = result["benchmark"]
        top1 = result["predictions"][0]
        top1_str = f"{top1['label'][:14]}({top1['probability']*100:.0f}%)"

        row = (
            f"{name:<22} "
            f"{result['parameters_m']:>10.2f} "
            f"{result['model_size_mb']:>9.2f} "
            f"{bench['avg_time_ms']:>10.2f} "
            f"{bench['throughput']:>13.1f} "
            f"{bench['gpu_memory_mb']:>12.1f} "
            f"{top1_str:>20}"
        )
        print(row)

    print_separator("-", len(header) + 5)

    # -- 5. 분석 및 순위 --
    print_header("[5] Performance Analysis", "-")

    # 추론 속도 순위
    speed_rank = sorted(results.items(), key=lambda x: x[1]["benchmark"]["avg_time_ms"])
    print("\n  << Inference Speed Ranking (fastest first) >>")
    for rank, (name, result) in enumerate(speed_rank, 1):
        medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f"[{rank}th]")
        bench = result["benchmark"]
        print(f"    {medal:>6} {name:<22} {bench['avg_time_ms']:.2f}ms (+/-{bench['std_time_ms']:.2f}ms)")

    # 모델 크기 순위
    size_rank = sorted(results.items(), key=lambda x: x[1]["model_size_mb"])
    print("\n  << Model Size Ranking (smallest first) >>")
    for rank, (name, result) in enumerate(size_rank, 1):
        medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f"[{rank}th]")
        print(f"    {medal:>6} {name:<22} {result['model_size_mb']:.2f}MB ({result['parameters_m']:.2f}M params)")

    # 효율성 순위 (속도 대비 크기)
    efficiency_rank = sorted(
        results.items(),
        key=lambda x: x[1]["benchmark"]["avg_time_ms"] * x[1]["model_size_mb"]
    )
    print("\n  << Overall Efficiency Ranking (speed x size, lower=better) >>")
    for rank, (name, result) in enumerate(efficiency_rank, 1):
        medal = {1: "[1st]", 2: "[2nd]", 3: "[3rd]"}.get(rank, f"[{rank}th]")
        score = result["benchmark"]["avg_time_ms"] * result["model_size_mb"]
        print(f"    {medal:>6} {name:<22} Efficiency score: {score:.1f}")

    # -- 6. Top-5 예측 상세 --
    print_header("[6] Top-5 Classification Results", "-")

    for name, result in results.items():
        print(f"\n  >> {name}:")
        for pred in result["predictions"]:
            bar_len = int(pred["probability"] * 30)
            bar = "#" * bar_len + "." * (30 - bar_len)
            print(f"    #{pred['rank']} [{bar}] {pred['probability']*100:5.1f}%  {pred['label']}")

    # -- 7. 추천 --
    print_header("[7] Model Recommendation Guide", "-")

    fastest = speed_rank[0][0]
    smallest = size_rank[0][0]
    most_efficient = efficiency_rank[0][0]

    print(f"""
  *** Best Picks ***

    * Fastest Inference : {fastest}
    * Smallest Size     : {smallest}
    * Best Efficiency   : {most_efficient}

  *** Use Case Recommendations ***

    * Real-time inference (low latency) -> MobileNetV3-Small / ShuffleNetV2
    * Mobile deployment                 -> MobileNetV3-Small / SqueezeNet
    * Accuracy-Speed balance            -> EfficientNet-B0 / MobileNetV3-Large
    * Education / Prototyping           -> ResNet-18
    * Edge devices                      -> MobileNetV2 / ShuffleNetV2
    """)

    print_header("[DONE] Benchmark Complete!", "=")


if __name__ == "__main__":
    main()
