"""
서버 실행 스크립트
=================
uvicorn으로 FastAPI 서버를 실행합니다.

사용법:
    python run_server.py
    python run_server.py --host 0.0.0.0 --port 8080
"""

import argparse
import sys
import io
import uvicorn

# Windows cp949 인코딩 문제 해결
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def main():
    parser = argparse.ArgumentParser(description="딥러닝 API 서버 실행")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="바인딩 호스트 (기본값: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="포트 번호 (기본값: 8000)")
    parser.add_argument("--reload", action="store_true", help="코드 변경 시 자동 재시작")
    args = parser.parse_args()

    print(f"🚀 딥러닝 API 서버를 시작합니다...")
    print(f"   http://{args.host}:{args.port}")
    print(f"   Swagger UI: http://localhost:{args.port}/docs")

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
