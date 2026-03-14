"""
프론트엔드 UI 라우터
=====================
사용자가 웹상에서 객체 탐지를 테스트할 수 있는 웹 UI 엔드포인트입니다.
"""

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

router = APIRouter()

# 템플릿 디렉토리 설정
templates = Jinja2Templates(directory="app/templates")

@router.get("/ui/detect", response_class=templates.TemplateResponse, summary="객체 탐지 웹 UI", tags=["UI"])
async def detect_ui(request: Request):
    """
    객체 탐지 결과를 웹 브라우저에서 동적으로 시각화하는 페이지를 렌더링합니다.
    """
    return templates.TemplateResponse(request=request, name="detect.html")

@router.get("/ui/smart-doc", response_class=templates.TemplateResponse, summary="스마트 문서 자동 분류기 웹 UI", tags=["UI"])
async def smart_doc_ui(request: Request):
    """
    명함 또는 영수증을 업로드하여 분류 및 정보 추출 테스트를 하는 페이지를 렌더링합니다.
    """
    return templates.TemplateResponse(request=request, name="smart_doc.html")
