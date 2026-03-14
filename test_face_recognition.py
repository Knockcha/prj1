"""
얼굴 인식(Face Recognition) 테스트 스크립트
=============================================
2장의 이미지를 입력받아 동일 인물 여부를 판별하고 유사도를 출력합니다.

사용법:
  1) 데모 모드 (인자 없이 실행 - LFW 데이터셋 자동 다운로드):
     python test_face_recognition.py

  2) 이미지 직접 지정:
     python test_face_recognition.py --image1 face1.jpg --image2 face2.jpg

  3) 임계값 및 모델 변경:
     python test_face_recognition.py --image1 a.jpg --image2 b.jpg --threshold 0.5 --model Facenet

지원 모델: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace, GhostFaceNet
"""

import os
import sys
import io
import argparse
import time

# Windows cp949 인코딩 문제 해결
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# TensorFlow 경고 메시지 최소화
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
from PIL import Image

# ─────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────
DEFAULT_MODEL = "ArcFace"
DEFAULT_DETECTOR = "retinaface"
DEFAULT_METRIC = "cosine"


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


def prepare_lfw_demo_images(cache_dir: str) -> dict:
    """
    LFW (Labeled Faces in the Wild) 데이터셋에서
    동일인물 쌍과 다른인물 쌍을 준비합니다.

    Returns:
        dict: 이미지 경로 정보
    """
    from sklearn.datasets import fetch_lfw_people

    print("  LFW 데이터셋 로드 중 (최초 실행 시 다운로드)...")
    lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0)

    # 동일인물: 가장 많은 사진을 가진 사람에서 2장 선택
    target_names = lfw.target_names
    targets = lfw.target

    # 사진 수가 많은 인물 상위 2명 찾기
    unique, counts = np.unique(targets, return_counts=True)
    sorted_idx = np.argsort(-counts)  # 내림차순

    person_a_id = unique[sorted_idx[0]]
    person_b_id = unique[sorted_idx[1]]
    person_a_name = target_names[person_a_id]
    person_b_name = target_names[person_b_id]

    print(f"  동일인물 테스트: {person_a_name} (사진 {counts[sorted_idx[0]]}장)")
    print(f"  다른인물 테스트: {person_b_name} (사진 {counts[sorted_idx[1]]}장)")

    # 인물 A의 사진 2장
    person_a_indices = np.where(targets == person_a_id)[0]
    # 가장 다른 느낌의 사진을 선택하기 위해 첫번째와 마지막 사진 선택
    idx_a1 = person_a_indices[0]
    idx_a2 = person_a_indices[len(person_a_indices) // 2]

    # 인물 B의 사진 1장
    person_b_indices = np.where(targets == person_b_id)[0]
    idx_b1 = person_b_indices[0]

    # 이미지 저장 (grayscale → RGB 변환하여 저장)
    images_info = {}
    save_pairs = [
        (idx_a1, "same_person_1.jpg", f"{person_a_name} - Photo 1"),
        (idx_a2, "same_person_2.jpg", f"{person_a_name} - Photo 2"),
        (idx_b1, "diff_person.jpg", f"{person_b_name} - Photo"),
    ]

    for idx, filename, desc in save_pairs:
        save_path = os.path.join(cache_dir, filename)
        img_array = lfw.images[idx]

        # float → uint8 변환
        if img_array.max() <= 1.0:
            img_array = (img_array * 255).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)

        # 그레이스케일인 경우 RGB로 변환
        if len(img_array.shape) == 2:
            img = Image.fromarray(img_array, mode='L').convert('RGB')
        else:
            img = Image.fromarray(img_array)

        # 이미지 크기 확대 (DeepFace 얼굴 탐지 정확도 향상, 최소 400px)
        target_width = 400
        if img.size[0] < target_width:
            scale = max(target_width // img.size[0], 2)
            img = img.resize((img.size[0] * scale, img.size[1] * scale), Image.LANCZOS)

        img.save(save_path, quality=95)
        print(f"  [{desc}] 저장됨: {img.size[0]}x{img.size[1]} ({os.path.getsize(save_path) / 1024:.1f} KB)")

        images_info[filename] = {
            "path": save_path,
            "desc": desc,
        }

    images_info["person_a_name"] = person_a_name
    images_info["person_b_name"] = person_b_name

    return images_info


def verify_faces(img1_path: str, img2_path: str, model_name: str = DEFAULT_MODEL,
                 detector_backend: str = DEFAULT_DETECTOR, distance_metric: str = DEFAULT_METRIC,
                 threshold: float = None) -> dict:
    """
    두 이미지의 얼굴을 비교하여 동일인물 여부를 판별합니다.

    Args:
        img1_path: 첫 번째 이미지 경로
        img2_path: 두 번째 이미지 경로
        model_name: 사용할 모델 이름
        detector_backend: 얼굴 탐지 백엔드
        distance_metric: 거리 측정 방식 (cosine, euclidean, euclidean_l2)
        threshold: 유사도 임계값 (None이면 모델 기본값 사용)

    Returns:
        dict: 비교 결과
    """
    from deepface import DeepFace

    print(f"\n  모델       : {model_name}")
    print(f"  탐지기     : {detector_backend}")
    print(f"  거리 측정  : {distance_metric}")

    start_time = time.time()

    try:
        result = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enforce_detection=True,
        )

        elapsed = time.time() - start_time

        # 커스텀 임계값 적용
        if threshold is not None:
            result["threshold"] = threshold
            result["verified"] = result["distance"] < threshold

        # 유사도 점수 계산 (cosine distance → similarity)
        if distance_metric == "cosine":
            similarity = (1 - result["distance"]) * 100
        else:
            similarity = max(0, (1 - result["distance"] / 4.0)) * 100  # 대략적 변환

        result["similarity_pct"] = similarity
        result["elapsed_sec"] = elapsed

        return result

    except Exception as e:
        elapsed = time.time() - start_time
        error_msg = str(e)
        print(f"  [경고] 탐지 실패: {error_msg[:100]}")

        # RetinaFace 실패 시 opencv 탐지기로 폴백 시도
        if detector_backend != "opencv":
            print(f"  [재시도] opencv 탐지기로 폴백...")
            try:
                result = DeepFace.verify(
                    img1_path=img1_path,
                    img2_path=img2_path,
                    model_name=model_name,
                    detector_backend="opencv",
                    distance_metric=distance_metric,
                    enforce_detection=False,
                )
                elapsed = time.time() - start_time

                if threshold is not None:
                    result["threshold"] = threshold
                    result["verified"] = result["distance"] < threshold

                if distance_metric == "cosine":
                    similarity = (1 - result["distance"]) * 100
                else:
                    similarity = max(0, (1 - result["distance"] / 4.0)) * 100

                result["similarity_pct"] = similarity
                result["elapsed_sec"] = elapsed
                result["fallback_detector"] = "opencv"
                return result

            except Exception as e2:
                print(f"  [오류] 폴백도 실패: {str(e2)[:100]}")

        return {
            "verified": False,
            "distance": -1,
            "threshold": threshold,
            "similarity_pct": 0,
            "elapsed_sec": elapsed,
            "error": error_msg,
        }


def print_result(result: dict, label: str = ""):
    """비교 결과를 보기 좋게 출력합니다."""
    if label:
        print(f"\n  >> {label}")

    print_separator("-", 50)

    if "error" in result:
        print(f"  [오류] {result['error']}")
        return

    verified = result.get("verified", False)
    distance = result.get("distance", -1)
    threshold = result.get("threshold", -1)
    similarity = result.get("similarity_pct", 0)
    elapsed = result.get("elapsed_sec", 0)

    # 결과 표시
    status = "동일 인물입니다 [O]" if verified else "다른 인물입니다 [X]"
    print(f"  판정 결과  : {status}")
    print(f"  유사도     : {similarity:.2f}%")
    print(f"  거리 값    : {distance:.6f}")
    print(f"  임계값     : {threshold:.6f}")
    print(f"  처리 시간  : {elapsed:.2f}초")

    # 얼굴 영역 정보
    if "facial_areas" in result:
        areas = result["facial_areas"]
        if "img1" in areas:
            a = areas["img1"]
            print(f"  얼굴1 위치 : x={a.get('x', '?')}, y={a.get('y', '?')}, "
                  f"w={a.get('w', '?')}, h={a.get('h', '?')}")
        if "img2" in areas:
            a = areas["img2"]
            print(f"  얼굴2 위치 : x={a.get('x', '?')}, y={a.get('y', '?')}, "
                  f"w={a.get('w', '?')}, h={a.get('h', '?')}")

    print_separator("-", 50)


def run_demo_tests(cache_dir: str, model_name: str, detector_backend: str,
                   distance_metric: str, threshold: float = None):
    """
    데모 테스트: LFW 데이터셋의 인물 사진으로 동일인물 / 다른인물 테스트를 수행합니다.
    """
    print_header("[2] LFW 데이터셋에서 데모 이미지 준비", "-")

    try:
        images_info = prepare_lfw_demo_images(cache_dir)
    except Exception as e:
        print(f"\n  [오류] LFW 데이터셋 로드 실패: {e}")
        print("         --image1, --image2 인자를 직접 지정하여 실행해주세요.")
        return

    person_a = images_info["person_a_name"]
    person_b = images_info["person_b_name"]
    img1_path = images_info["same_person_1.jpg"]["path"]
    img2_path = images_info["same_person_2.jpg"]["path"]
    img3_path = images_info["diff_person.jpg"]["path"]

    # ── 테스트 1: 동일 인물 비교 ──
    print_header(f"[3] 테스트 1: 동일 인물 비교 ({person_a})", "-")
    print(f"  이미지1: {images_info['same_person_1.jpg']['desc']}")
    print(f"  이미지2: {images_info['same_person_2.jpg']['desc']}")

    result1 = verify_faces(img1_path, img2_path, model_name, detector_backend,
                           distance_metric, threshold)
    print_result(result1, f"동일 인물 테스트 ({person_a})")

    # ── 테스트 2: 다른 인물 비교 ──
    print_header(f"[4] 테스트 2: 다른 인물 비교 ({person_a} vs {person_b})", "-")
    print(f"  이미지1: {images_info['same_person_1.jpg']['desc']}")
    print(f"  이미지2: {images_info['diff_person.jpg']['desc']}")

    result2 = verify_faces(img1_path, img3_path, model_name, detector_backend,
                           distance_metric, threshold)
    print_result(result2, f"다른 인물 테스트 ({person_a} vs {person_b})")

    # ── 결과 요약 ──
    print_header("[5] 테스트 결과 요약", "=")

    test1_correct = result1.get('verified', False)
    test2_correct = not result2.get('verified', True)

    print(f"""
  +---------------------------------------------------------+
  |  테스트 1: 동일 인물 ({person_a})
  |  결과: {'동일 인물 판정 - 정답 [O]' if test1_correct else '다른 인물 판정 - 오답 [X]'}
  |  유사도: {result1.get('similarity_pct', 0):.2f}%
  |
  |  테스트 2: 다른 인물 ({person_a} vs {person_b})
  |  결과: {'다른 인물 판정 - 정답 [O]' if test2_correct else '동일 인물 판정 - 오답 [X]'}
  |  유사도: {result2.get('similarity_pct', 0):.2f}%
  +---------------------------------------------------------+
    """)

    correct = int(test1_correct) + int(test2_correct)
    print(f"  테스트 정확도: {correct}/2 ({correct / 2 * 100:.0f}%)")


# ─────────────────────────────────────────────
# 메인 실행
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="얼굴 인식(Face Recognition) 테스트 - 2장의 이미지가 동일 인물인지 비교합니다.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # 데모 모드 (LFW 데이터셋 자동 다운로드 테스트)
  python test_face_recognition.py

  # 이미지 직접 비교
  python test_face_recognition.py --image1 face1.jpg --image2 face2.jpg

  # 임계값 및 모델 변경
  python test_face_recognition.py --image1 a.jpg --image2 b.jpg --threshold 0.5 --model Facenet
        """,
    )
    parser.add_argument("--image1", type=str, default=None,
                        help="첫 번째 이미지 경로")
    parser.add_argument("--image2", type=str, default=None,
                        help="두 번째 이미지 경로")
    parser.add_argument("--threshold", type=float, default=None,
                        help="유사도 임계값 (기본값: 모델별 기본값 사용, ArcFace=0.68)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        choices=["VGG-Face", "Facenet", "Facenet512", "OpenFace",
                                 "DeepFace", "DeepID", "ArcFace", "Dlib", "SFace",
                                 "GhostFaceNet"],
                        help=f"사용할 얼굴 인식 모델 (기본값: {DEFAULT_MODEL})")
    parser.add_argument("--detector", type=str, default=DEFAULT_DETECTOR,
                        choices=["opencv", "ssd", "dlib", "mtcnn", "retinaface",
                                 "mediapipe", "yolov8", "yunet", "fastmtcnn",
                                 "centerface"],
                        help=f"얼굴 탐지 백엔드 (기본값: {DEFAULT_DETECTOR})")
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC,
                        choices=["cosine", "euclidean", "euclidean_l2"],
                        help=f"거리 측정 방식 (기본값: {DEFAULT_METRIC})")

    args = parser.parse_args()

    print_header("얼굴 인식(Face Recognition) 테스트", "=")

    # -- 1. 환경 정보 --
    print_header("[1] 환경 정보", "-")
    print(f"  Python       : {sys.version.split()[0]}")

    try:
        import tensorflow as tf
        print(f"  TensorFlow   : {tf.__version__}")
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  GPU (TF)     : {len(gpus)}개 감지됨")
            for g in gpus:
                print(f"               : {g.name}")
        else:
            print(f"  GPU (TF)     : 사용 불가 (CPU 모드)")
    except ImportError:
        print(f"  TensorFlow   : 미설치")

    print(f"  모델         : {args.model}")
    print(f"  탐지기       : {args.detector}")
    print(f"  거리 측정    : {args.metric}")
    if args.threshold is not None:
        print(f"  임계값       : {args.threshold}")
    else:
        print(f"  임계값       : 모델 기본값")

    # -- 캐시 디렉토리 준비 --
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "face")
    os.makedirs(cache_dir, exist_ok=True)

    # -- 실행 모드 분기 --
    if args.image1 and args.image2:
        # 사용자 지정 이미지 모드
        if not os.path.exists(args.image1):
            print(f"\n  [오류] 이미지를 찾을 수 없습니다: {args.image1}")
            sys.exit(1)
        if not os.path.exists(args.image2):
            print(f"\n  [오류] 이미지를 찾을 수 없습니다: {args.image2}")
            sys.exit(1)

        print_header("[2] 사용자 지정 이미지 비교", "-")
        print(f"  이미지1: {args.image1}")
        print(f"  이미지2: {args.image2}")

        # 이미지 정보
        for path in [args.image1, args.image2]:
            try:
                img = Image.open(path)
                print(f"    -> {os.path.basename(path)}: {img.size[0]}x{img.size[1]}")
            except Exception as e:
                print(f"    -> {os.path.basename(path)}: 읽기 실패 ({e})")

        result = verify_faces(args.image1, args.image2, args.model, args.detector,
                              args.metric, args.threshold)
        print_result(result, "사용자 지정 이미지 비교")

    elif args.image1 or args.image2:
        print("\n  [오류] --image1과 --image2를 모두 지정해야 합니다.")
        sys.exit(1)
    else:
        # 데모 모드
        print("\n  * 인자가 지정되지 않아 데모 모드로 실행합니다.")
        print("  * LFW 데이터셋에서 인물 사진을 로드하여 동일인물/다른인물 테스트를 수행합니다.")
        run_demo_tests(cache_dir, args.model, args.detector, args.metric, args.threshold)

    print_header("[완료] 얼굴 인식 테스트 종료", "=")


if __name__ == "__main__":
    main()
