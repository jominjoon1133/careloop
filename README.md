# CareLoop

CareLoop는 카페 키오스크를 내 속도로 연습하는 웹 앱입니다. 간단한 주문 미션을 수행하면서 메뉴 선택, 옵션 변경, 장바구니 확인, 모의 결제를 연습할 수 있습니다.

## 공개 페이지에서 체험하기

GitHub Pages에서는 주문 연습, 웹캠 기반 표정 랜드마크와 정서 좌표, 기본 주문 안내, 차·글귀·클래식 카드, 연습 기록을 체험할 수 있습니다. 웹캠을 사용하려면 브라우저에서 카메라 권한을 허용해 주세요. 표정 좌표는 얼굴 움직임을 바탕으로 산출한 참고값입니다.

## Gemini를 연결한 로컬 시연

Python 3.11 이상이 필요합니다. 저장소를 내려받은 뒤 해당 폴더에서 PowerShell로 실행합니다.

```powershell
python -m pip install -r requirements.txt
$env:CARELOOP_LOCAL_SETUP = "1"
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

[로컬 CareLoop](http://127.0.0.1:8000/)의 주문 도움 영역에서 **API 키 설정**을 눌러 본인의 Gemini API 키를 입력하고 **연결 테스트**를 진행합니다. 키는 로컬 서버가 실행되는 동안 사용됩니다. 파일로 설정하려면 `.env.example`을 `.env`로 복사하고 로컬 `.env`의 `GEMINI_API_KEY`를 설정한 뒤 서버를 실행합니다.

과제 시연 영상에서는 웹캠 정서 좌표와 문장 단서의 불일치 표시, Gemini의 단계 안내와 정서 전환 카드, 주문 재개 기록, 카드 리더기를 통한 모의 결제를 보여줍니다.
