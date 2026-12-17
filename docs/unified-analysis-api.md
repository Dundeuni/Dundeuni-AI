# 이미지·텍스트 분석에 같은 주소 사용하기

BE의 이미지 분석 설정 `AI_SERVER_BASE_URL`과 텍스트 분석 설정 `AI_SERVICE_BASE_URL`에 같은 주소를 지정한다. 로컬에서 두 서버를 실행할 때는 `http://127.0.0.1:8765`를 사용한다. 원격 QA에서는 8765로 연결되는 HTTPS 주소를 사용한다. 8767은 외부에 공개하지 않는다.

## 실행 순서

1. 텍스트 모델의 실행 환경에서 기존 모델 설정과 서비스 토큰을 유지하고 텍스트 API를 `127.0.0.1:8767`에 실행한다. 예를 들어 저장소의 텍스트 API는 `text-ai`에서 `python -m uvicorn ai_text.api:app --host 127.0.0.1 --port 8767 --no-access-log --no-proxy-headers`로 실행한다. 별도 모델 패키지는 해당 패키지의 진입점을 사용한다.
2. 이미지 서버 환경에 루트 `requirements.txt`의 의존성을 준비한다. PowerShell에서 아래 설정을 적용한 뒤 기존 이미지 서버 실행 명령을 그대로 사용한다. 라우팅만 확인할 때는 저장소 루트에서 아래 모의 서버를 사용할 수 있다. 모의 서버도 텍스트 요청은 실제로 전달하므로 가상 문장만 사용한다.

~~~powershell
$env:DUNDEUNI_QA_TEXT_ROUTES = '1'
$env:PYTHONPATH = "$PWD\src"
python -m image_analysis --mode mock --port 8765
~~~

3. 두 포트의 `GET /healthz`를 각각 확인한다. 8765의 준비 상태는 이미지 서버에만 해당한다. 기능을 끄려면 `DUNDEUNI_QA_TEXT_ROUTES`를 해제하고 이미지 서버를 재시작한다.

## 요청과 응답

- `POST /internal/v1/image-analyses`는 기존 이미지 분석 서버가 multipart 요청을 처리한다.
- `POST /internal/v1/text-analyses`는 JSON 본문과 Authorization, Content-Type, X-Request-ID를 같은 경로로 8767에 전달한다. 인증 토큰은 텍스트 서버에서 검증한다. BE에서 OCR을 마친 문장도 이 경로를 사용한다. 이미지 파일을 받는 텍스트 OCR 경로는 등록하지 않는다.

PowerShell에서 텍스트 서버와 일치하는 토큰을 환경 변수로 제공한 뒤 확인한다.

~~~powershell
$headers = @{ Authorization = "Bearer $env:AI_SERVICE_TOKEN"; 'X-Request-ID' = [guid]::NewGuid().ToString() }
$body = @{ analysisId = [guid]::NewGuid().ToString(); elementId = [guid]::NewGuid().ToString(); text = '내일 오후 두 시에 회의가 있습니다.' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8765/internal/v1/text-analyses' -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $body
~~~

성공 응답 예시(일부 필드) `{"status":"COMPLETED","sourceType":"TEXT","decision":"normal"}`. 요청과 응답의 ID가 일치하는지 확인한다. 모델 판정과 상태 코드는 그대로 전달한다.

인증 헤더 누락은 401, JSON 외 입력은 415, 본문이 65,536바이트를 초과하면 413을 반환한다. 텍스트 서버 연결 실패는 502, 시간 초과는 504다. HTTP 클라이언트 제한은 27초, 본문 수신을 포함한 처리 제한은 28초다. 텍스트 서버가 중단돼도 이미지 분석은 계속 처리한다.
