# 든든이 AI 학습 소스

앱 배포본에 연결한 모델을 기준으로 소스를 분류했다. 이 디렉터리는 학습용이며 서버가 가져오지 않는다. 각 단계는 별도 프로세스로 실행한다. 학습 전에 아래 입력을 준비해야 한다. 저장소만 내려받아 전체 학습을 재현할 수는 없다.

| 모델 | 외부 자산 | 팀에서 작성한 부분 | 학습 산출물 |
| --- | --- | --- | --- |
| PROBE CuRe | CuRe, PE-Core, SD 2.1, VGG19 | 이미지 중복 검사, 생성기 LoRA 학습, 생성 샘플 수집, 인코더 추가 학습 | encoder_detector.pt |
| C21 | Community Forensics ViT-S/16 | 데이터 분할, JPEG 변환, 384차원 특징 표준화와 분류기 학습 | frozen_head.json |
| STRIDE | FUSED 코드, TGIF 체크포인트, ConvNeXt | 장면 분리, 마스크 변환, 특징 추출, 가중합 분류 헤드와 마스크 학습 | training-weighted-mask.pt |
| F203 | FUSED, MaskCLIP | 특징 결합, 선형 분류기, 잔차·쌍·문맥 보정 | frozen.json과 하위 헤드 |
| TruFor | 외부 사전 학습 모델 | [추론 어댑터](../src/image_analysis/trufor.py) | 팀 추가 학습 없음 |
| A.X | skt/A.X-Encoder-base | [추론 코드와 판정 설정](../text-ai/ax31/) | epoch-31.safetensors. 학습 원본 확인 필요 |

## 출처를 확인하는 방법

[sources.json](sources.json)의 artifacts는 로컬 모델 파일에서 확인한 SHA-256이다. 이미지 서버의 [CuRe](../src/image_analysis/cure.py), [STRIDE](../src/image_analysis/stride_adapter.py), [재검사 모델 목록](../recheck_runtime/models.json), [A.X 배포 목록](../text-ai/ax31/assets/MODEL_MANIFEST.json)과 대조한다. C21·F203은 학습 산출물을 배포할 때 각각 head.json으로 바꿨다. F203은 v80 → v71 → v61 순서로 하위 헤드 해시를 확인했다.

original_sha256 키는 이 폴더 기준 경로이며 값은 정리 전 로컬 소스의 해시다. 학습 당시 해시를 확인한 CuRe 2,048장 단계와 달리 STRIDE는 배포 가중치, 저장 형식, 헤드 종류와 에폭을 기준으로 연결했다. STRIDE 학습 당시 소스 전체의 해시는 확인하지 못했다.

제출본은 개인 경로를 환경변수로 바꾸고 비교 보고서, 서비스와 무관한 평가 실행부를 제외했다. CuRe 초기화와 v57 입력 준비는 별도 스크립트로 분리했다. v71은 배포할 train.py로 실행 전 해시를 만들고 v75는 하위 헤드와 분할을 검사한다. 이전 실행의 비교 보고서는 요구하지 않는다. 선택 기준, 손실 계산, 학습 중 검증과 입력 검사는 코드에 남겼다. 실험 결과표, 실제 샘플별 점수, 학습 로그와 체크포인트는 포함하지 않았다.

## 실행 전 준비

- [PROBE CuRe](probe_cure/README.md), [C21과 F203](forensics_lab/README.md), [STRIDE](stride/README.md)별로 가상환경과 작업 폴더를 분리한다. 원본 실험 폴더에 덮어쓰지 않는다. 입력 검사를 유지하기 위해 Python 최적화 옵션(-O)을 사용하지 않는다.
- 외부 모델 소스와 가중치, 데이터셋, 비공개 분할 목록과 특징 캐시는 별도로 준비한다. 각 제공처의 이용 조건과 재배포 허용 범위를 확인한 자료만 전달한다. 이 목록으로 재배포 권한이 확인되지는 않는다.
- API와 서버 실행은 [통합 API](../docs/unified-analysis-api.md), [재검사 실행](../docs/recheck-runtime.md), [AWS 설정](../docs/aws-ubuntu.md)을 따른다.
- 저장소 루트에서 `python -m pytest -q tests/test_training_sources.py`로 코드 구문과 배포 식별자를 검사한다. 이 검사는 GPU 학습이나 가중치 재생성을 수행하지 않는다.

## A.X 31에폭 인수 항목

course-sms-a-full-35epoch 실행 기록에는 SMS-A 학습 31,196건, 배치 16, 학습률 0.0002, LoRA rank 16과 alpha 32, 인코더 마지막 6개 층의 attn.Wqkv와 attn.Wo가 기록돼 있다. 30에폭에서 옵티마이저를 복원한 뒤 저장한 31에폭 어댑터를 배포했다.

담당자에게 같은 실행의 SMS-A 정제·분할·토큰화 코드, LoRA 학습과 재개·저장 코드, 실행 인자와 의존성 목록을 받아야 한다. 원본 파일은 줄바꿈을 바꾸기 전에 `Get-FileHash -Algorithm SHA256 -LiteralPath <파일경로>`로 확인한다. 대조할 값은 sources.json의 ax31.training_code_sha256이다. 전처리 파일이 따로 있다면 실행 기록도 확인한다. 다른 A.X 실험의 학습 파일은 포함하지 않았다.
