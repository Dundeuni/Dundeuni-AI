# A.X 31에폭 텍스트 위험 분석

QA에서는 HyperCLOVA X 대신 이 패키지의 `ax_text.api:app`을 실행한다. 기존 API는 이전 버전으로 돌아갈 때 사용할 수 있다. 두 서버를 같은 포트에서 동시에 실행하지 않는다.

## 준비

- Python 3.12 전용 환경에서 장치에 맞는 PyTorch를 먼저 준비한다. 전달본의 기준 버전은 2.9.1이다. 이 폴더의 `requirements.txt`를 사용하고 테스트 환경에는 `requirements-check.txt`를 사용한다.
- 팀에서 전달받은 베이스 모델 폴더와 31에폭 LoRA 파일은 저장소 밖에 둔다. 필요한 파일 목록과 SHA-256은 `assets/MODEL_MANIFEST.json`에 있다. 파일이 없거나 해시가 다르면 시작이 중단된다. 수업용 비상업 연구 범위에서 사용한다.
- BE와 같은 서비스 토큰을 환경 변수 `AI_SERVICE_TOKEN`으로 주입한다. 공백 없이 32자 이상이어야 한다. 기존 버전의 `AI_TEXT_MODEL_DIR`은 사용하지 않는다.

## 실행

`text-ai/ax31`에서 PowerShell을 연다. `AX31_ASSETS`는 전달본의 runtime과 assets를 포함하는 ax31 폴더의 절대 경로로 설정한다.

~~~powershell
$env:PYTHONPATH = "$PWD/src"
$env:AI_TEXT_PACKAGE_ROOT = "$PWD"
$env:AI_TEXT_BASE_DIR = "$env:AX31_ASSETS/runtime/ax-base"
$env:AI_TEXT_ADAPTER_PATH = "$env:AX31_ASSETS/assets/epoch-31.safetensors"
$env:AI_TEXT_DEVICE = "cpu"
$env:HF_HUB_OFFLINE = "1"
python -m pytest tests -q
python -m uvicorn ax_text.api:app --host 127.0.0.1 --port 8767 --no-access-log --no-proxy-headers
~~~

테스트는 모의 로짓으로 경계와 API를 검증한다. 서버 기동 후 `GET /healthz`에서 `ax-epoch31-8320278bb95a`와 `ax31-context768-devfn-v1`을 확인한다. [통합 서버 설정과 요청 예시](../../docs/unified-analysis-api.md)에 따라 8765에서 직접 입력과 BE의 Gemini OCR 결과를 모두 `POST /internal/v1/text-analyses`로 보낸다. 요청·응답은 [OpenAPI](docs/openapi.json)를 참고한다.

입력은 최대 4,000자다. 긴 입력은 최대 768토큰 단위로 나누고 중복 범위를 보정해 분류 마진을 가중평균한다. 마진이 -4.15625보다 클 때 피싱으로 판정한다. BE는 riskScore를 0.5로 다시 나누지 않고 decision을 사용한다. 분석할 문자가 없으면 defer를 반환한다.
