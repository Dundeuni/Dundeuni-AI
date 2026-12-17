# C21과 F203 재검사 실행

C21은 CuRe 다음에, F203은 STRIDE와 TruFor 다음에 실행한다. 각 단계 실행 여부는 기존 정책과 남은 시간에 따른다. 이 변경은 API 형식, 재검사 임계값과 시간 제한을 유지한다.

- C21은 RGB 이미지의 짧은 변을 440으로 맞추고 중앙 384×384 영역을 자른다. Community Forensics ViT-S/16의 특징 384개를 표준화한 뒤 선형 분류기로 점수를 계산한다.
- F203은 FUSED OpenSDI·So-Fake와 MaskCLIP에 512×512 입력을 사용한다. 두 FUSED 특징과 MaskCLIP 통계를 결합한 뒤 임베딩과 공간 특징으로 점수를 보정한다.
- models.json의 threshold는 각 헤드가 맞는지 대조하는 값이다. 서비스 판정에는 기존 재검사 정책을 사용한다.

## 설치

저장소 루트에서 실행한다. 모델과 외부 코드는 Git 작업 폴더 밖의 신뢰할 수 있는 디렉터리에 준비한다. 다음은 Linux CPU 워커 예시다. API 서버와 워커는 가상환경을 분리한다.

~~~bash
export DUNDEUNI_RECHECK_ASSETS="$HOME/dundeuni-models"
python3.11 -m venv "$DUNDEUNI_RECHECK_ASSETS/.venv"
export DUNDEUNI_RECHECK_PYTHON="$DUNDEUNI_RECHECK_ASSETS/.venv/bin/python"
"$DUNDEUNI_RECHECK_PYTHON" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
"$DUNDEUNI_RECHECK_PYTHON" -m pip install -r recheck_runtime/requirements.txt
"$DUNDEUNI_RECHECK_PYTHON" -m pip check
~~~

Windows PowerShell에서 기존 워커 가상환경을 지정하려면 다음과 같이 설정한다. 경로는 실제 배치 위치에 맞춘다.

~~~powershell
$env:DUNDEUNI_RECHECK_ASSETS = Join-Path $HOME 'dundeuni-models'
$env:DUNDEUNI_RECHECK_PYTHON = Join-Path $env:DUNDEUNI_RECHECK_ASSETS '.venv\Scripts\python.exe'
~~~

DUNDEUNI_RECHECK_ASSETS가 있으면 저장소의 recheck_runtime을 사용한다. 없으면 기존 DUNDEUNI_FORENSICS_LAB 방식으로 실행한다. DUNDEUNI_RECHECK_PYTHON을 생략하면 모델 폴더의 .venv에서 운영체제별 Python을 찾는다. 상주 워커와 재시작 워커에도 같은 설정이 적용된다. 서버에서 사용하려면 기존 DUNDEUNI_RECHECK=1과 승인된 정책 경로 및 SHA-256 설정을 유지하고 서버를 다시 시작한다. CPU 환경에서는 DUNDEUNI_MASKCLIP_CUDA를 설정하지 않는다.

## 모델 폴더 구성

~~~text
models/
  community_forensics/config.json
  community_forensics/model.safetensors
  supervised_generation_c21f06af8b3bc5e0/head.json
  supervised_manipulation_f203a8ba7fb3b64f/head.json
  maskclip/MaskCLIP_sd15_20241109_08_53_19.pth
research/
  improvement_v71_pair_refinement/frozen.json
  improvement_v61_residual_adapter/frozen.json
weights/FUSED/
  open_clip_pytorch_model.bin
  fused_opensdi.pth
  fused_sofake.pth
vendor/
  fused/         # fused/ 및 configs/model/fused.yaml 포함
  opensdi/       # model/MaskCLIP.py 포함
  openai_clip/   # clip/ 포함
  IMDLBenCo/     # registry.py 및 utils/ 포함
~~~

C21만 실행할 때는 community_forensics와 supervised_generation만 필요하다. F203의 frozen.json 두 개는 학습된 헤드다. 경로 구분자는 코드에서 변환하므로 JSON 원본을 수정하지 않는다. FORENSICS_FUSED_SOURCE는 weights/FUSED의 상위 기준 디렉터리, FORENSICS_MASKCLIP_REGISTRY는 registry.py가 있는 폴더로 따로 지정할 수 있다. vendor/extra가 있으면 MaskCLIP의 Python 의존성 검색 경로에 추가한다.

## 외부 자산

외부 코드와 가중치는 별도 설치한다. 아래 표의 라이선스는 표시된 자산에만 적용한다. 배포 권한을 확인하지 못한 파일은 배포 패키지에 넣기 전에 권한을 확인한다.

| 자산 | 원본 및 확인 범위 |
| --- | --- |
| Community Forensics | [384 모델](https://huggingface.co/OwensLab/commfor-model-384) 모델 카드 MIT |
| FUSED | [코드](https://github.com/AntonNuzhdin/FUSED) 기준 리비전 e8580ebad33decf0787a96133af4fafee640e024. [가중치](https://huggingface.co/aonuzhdin/FUSED) 카드 MIT. 외부 백본 및 파생 코드 조건은 별도 확인 |
| MaskCLIP | [OpenSDI](https://github.com/iamwangyabin/OpenSDI) 기준 리비전 02c93d4891303637cb5d6852d3de63a099d69843. [체크포인트](https://huggingface.co/nebula/MaskCLIP-weights)와 코드의 재배포 허용 범위 미확인 |
| CLIP | [OpenAI CLIP](https://github.com/openai/CLIP) MIT |
| IMDLBenCo | [저장소](https://github.com/scu-zjz/IMDLBenCo) CC BY 4.0. 출처 및 수정 사항 표시 |

## 검증

저장소 루트에서 아래 명령으로 원본 이미지 한 장을 각각 검사한다. 입력은 sample.png로 준비한다. 출력 파일에는 모델 점수 하나를 기록한다.

~~~bash
for model in C21 F203; do
  "$DUNDEUNI_RECHECK_PYTHON" -I -B src/image_analysis/recheck_worker.py "$DUNDEUNI_RECHECK_ASSETS" "$model" sample.png "$model-score.json"
done
~~~

워커는 sha256.json의 해시를 확인한 뒤 저장소의 Python 파일과 models.json을 검사한다. 헤드, 하위 헤드와 모델 가중치 해시도 로드 시 검사한다. 외부 vendor 소스는 검증 대상에 포함하지 않으므로 설치 전에 출처와 리비전을 확인한다. FUSED는 해시 검증 후 신뢰한 체크포인트를 역직렬화한다.

추론 코드를 수정하면 LF로 저장하고 변경된 파일의 SHA-256을 sha256.json에 반영한다. 이 파일의 SHA-256을 src/image_analysis/recheck_worker.py의 MANIFEST_SHA256에 반영한다. 모델 파일이 예상 해시와 다르면 먼저 원본을 확인한다. 재검사 정책 해시는 별개다.

~~~bash
python -m pytest -q tests/test_recheck_runtime.py tests/test_recheck.py tests/test_resident.py
~~~
