"""
스마트 문서 분류기 엔드포인트
=============================
OCR을 활용해 이미지가 명함인지 영수증인지 자동 분류하고,
정규표현식과 레이아웃(Line) 분석을 통해 핵심 정보(품목, 결제수단 등)를 정교하게 추출하는 API입니다.
"""

import time
import re
from io import BytesIO

import numpy as np
from fastapi import APIRouter, File, UploadFile
from PIL import Image

from app.models.manager import model_manager

router = APIRouter()

# 정규표현식 패턴
EMAIL_PATTERN = re.compile(r'[a-zA-Z0-9_\.\-]+@[a-zA-Z0-9\-]+\.[a-zA-Z0-9\-\.]+')
PHONE_PATTERN = re.compile(r'(010|02|0[3-9]{1}[0-9]{1})[- ._]?\d{3,4}[- ._]?\d{4}')
# 쉼표가 있는 숫자(예: 1,000) 이거나, '원/KRW' 기호가 확실히 붙은 숫자만 금액으로 인정
MONEY_PATTERN = re.compile(r'\d{1,3}(?:,\d{3})+(?:\s*[원|KRW|₩])?|\d{3,}\s*[원|KRW|₩]')

RECEIPT_KEYWORDS = ['합계', '총액', '결제', '승인', '과세', '부가세', '영수증', '카드', '할부', '단말기', '판매', '거스름돈']
BIZCARD_KEYWORDS = ['대리', '과장', '차장', '부장', '대표', '이사', '매니저', '팀장', '주임', '연구원', '전화', '팩스', 'fax', 'tel']
PAYMENT_KEYWORDS = ['신용', '체크', '현금', '삼성페이', '카카오페이', '네이버페이', '애플페이', '비자', '마스터', '티머니']
EXCLUDE_ITEM_KEYWORDS = ['합계', '총', '과세', '면세', '부가세', '할인', '거스름돈', '승인', '단말기', '결제', '가맹점', '사업자', '대표', '주소', '전화', '판매', '잔액', '포인트', '할부', '과세물품', '면세물품']

@router.post("/api/smart-doc", summary="스마트 문서 분류 및 정교한 추출", tags=["스마트 문서"])
async def analyze_document(
    file: UploadFile = File(..., description="분석할 문서 이미지 파일 (명함/영수증 등)")
):
    # 1. 이미지 로드
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)

    start_time = time.time()

    # 2. OCR 수행 
    results = model_manager.ocr_reader.readtext(image_np)
    
    # 3. 레이아웃(Line) 그룹화: Y축(세로) 좌표를 기준으로 같은 줄에 있는 텍스트들을 묶어줍니다.
    text_nodes = []
    for bbox, text, conf in results:
        if conf >= 0.2:
            cx = (bbox[0][0] + bbox[1][0] + bbox[2][0] + bbox[3][0]) / 4
            cy = (bbox[0][1] + bbox[1][1] + bbox[2][1] + bbox[3][1]) / 4
            h = abs(bbox[0][1] - bbox[2][1])
            text_nodes.append({'text': text.strip(), 'cx': cx, 'cy': cy, 'h': h})

    text_nodes.sort(key=lambda x: x['cy'])
    lines = []
    current_line = []
    
    for node in text_nodes:
        if not current_line:
            current_line.append(node)
        else:
            mean_h = sum(n['h'] for n in current_line) / len(current_line)
            # Y좌표 차이가 높이의 50% 이내면 같은 줄로 간주
            if abs(node['cy'] - current_line[0]['cy']) < mean_h * 0.5:
                current_line.append(node)
            else:
                # X축 기준으로 정렬하여 줄 구성
                current_line.sort(key=lambda x: x['cx'])
                lines.append("   ".join([n['text'] for n in current_line]))
                current_line = [node]
    
    if current_line:
        current_line.sort(key=lambda x: x['cx'])
        lines.append("   ".join([n['text'] for n in current_line]))

    full_text = "\n".join(lines)
    full_text_flat = " ".join(lines)
    full_text_no_space = full_text_flat.replace(" ", "")

    # 4. 문서 종류 판별 스코어 계산
    receipt_score = 0
    bizcard_score = 0

    for kw in RECEIPT_KEYWORDS:
        if kw in full_text_no_space:
            receipt_score += 2
            
    for kw in BIZCARD_KEYWORDS:
        if kw in full_text_no_space:
            bizcard_score += 2

    emails = EMAIL_PATTERN.findall(full_text_flat)
    # 중복 제거 및 형식 통일
    phones = list(set([re.sub(r'[- ._]', '-', p.group()) for p in PHONE_PATTERN.finditer(full_text_flat)]))
    moneys = MONEY_PATTERN.findall(full_text_flat)

    if emails:
        bizcard_score += 10 * len(emails)
    if phones:
        bizcard_score += 10 * len(phones)
        
    # 명함의 핵심(이메일+전화번호)이 모두 있으면 압도적으로 명함일 확률이 높음
    if emails and phones:
        bizcard_score += 30
    
    if moneys:
        receipt_score += 5 * len(moneys)

    # 5. 분류 및 정보 추출 로직
    doc_type = "기타 문서"
    extracted_info = {}

    if receipt_score == 0 and bizcard_score == 0:
        doc_type = "기타 문서"
        extracted_info = {"요약": lines[:5] if len(lines) > 5 else lines}
    elif receipt_score > bizcard_score:
        doc_type = "영수증"
        total_amount = "찾을 수 없음"
        payment_method = "찾을 수 없음"
        detected_items = []
        
        # 결제 수단 추출
        for kw in PAYMENT_KEYWORDS:
            if kw in full_text_flat:
                payment_method = kw + ("카드" if kw in ['신용', '체크'] else "")
                break
        
        # 총 금액 및 품목 라인 추출
        for i, line in enumerate(lines):
            has_money = MONEY_PATTERN.findall(line)
            
            if has_money:
                # 총 결제 금액 라인 판별
                if any(k in line for k in ['합계', '결제', '승인', '대상액', '총']):
                    max_m = 0
                    for m in has_money:
                        val = int(re.sub(r'[^\d]', '', m))
                        if val > max_m: max_m = val
                    if max_m > 0:
                        total_amount = f"{max_m:,}원"
                
                # 가계부에 등록할 수 있는 물품/품목 단위 판별
                # 한 줄에 상품명과 가격이 같이 있는 경우 (예외 키워드가 없는 경우)
                elif not any(k in line for k in EXCLUDE_ITEM_KEYWORDS):
                    # 금액과 상품명 부분 정리
                    detected_items.append(line.strip())
            else:
                # 합계 키워드만 있고 금액은 다음 줄로 넘어간 경우 처리
                if any(k in line for k in ['합계', '승인금액', '결제금액', '총구매액']):
                    if i + 1 < len(lines):
                        next_moneys = MONEY_PATTERN.findall(lines[i+1])
                        if next_moneys:
                            max_m = 0
                            for m in next_moneys:
                                val = int(re.sub(r'[^\d]', '', m))
                                if val > max_m: max_m = val
                            if max_m > 0:
                                total_amount = f"{max_m:,}원"

        extracted_info = {
            "결제 수단": payment_method,
            "총 결제금액": total_amount,
            "구매/결제 내역": detected_items if detected_items else ["상세 품목을 감지하지 못했습니다."]
        }
    else:
        doc_type = "명함"
        
        extracted_info = {
            "이메일": emails[0] if emails else "찾을 수 없음",
            "연락처(전/휴)": list(set(phones)) if phones else ["찾을 수 없음"],
        }
        
        # 사람 이름 혹은 중요 직함 추정
        name_candidate = []
        company_candidate = []
        for line in lines[:8]:
            # 한글 2~4자로만 구성된 이름/직함 라인 (특수기호 제거)
            clean_line = re.sub(r'[^가-힣\s]', '', line).strip()
            name_match = re.search(r'^([가-힣]{2,4}\s?(대리|과장|차장|부장|대표|이사|매니저|팀장|주임|연구원)?)$', clean_line)
            if name_match and len(clean_line) > 1:
                name_candidate.append(clean_line)
            
            # 주식회사, (주), Corporation 등이 포함된 라인 (원래 줄 보존)
            if any(c in line for c in ["주식회사", "(주)", "INC", "Corp", "Inc"]):
                company_candidate.append(line.strip())
                
        if name_candidate:
            extracted_info["추정 성함/직급"] = list(set(name_candidate))
        if company_candidate:
            extracted_info["추정 회사명"] = list(set(company_candidate))


    inference_time_ms = (time.time() - start_time) * 1000

    return {
        "doc_type": doc_type,
        "bizcard_score": bizcard_score,
        "receipt_score": receipt_score,
        "extracted_info": extracted_info,
        "full_text_preview": full_text[:400] + "..." if len(full_text) > 400 else full_text,
        "inference_time_ms": round(inference_time_ms, 1)
    }
