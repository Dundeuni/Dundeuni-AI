# AWS Ubuntu에서 이미지·텍스트 QA 서버 실행

대상은 g4dn.xlarge 1대(T4 16GB, RAM 16GiB, 4 vCPU)다. 이 문서는 QA 절차다. T4 메모리와 지연 시간, 운영 배포 가능 여부는 실측 후 결정한다.

## 준비

Ubuntu x86_64에서 일반 계정으로 저장소 루트에서 실행한다. NVIDIA 드라이버, Python 3.9·3.11·3.12와 각 버전의 venv, Bash, curl이 필요하다. CUDA 11.3과 11.8용 PyTorch 휠을 함께 사용할 수 있는 드라이버를 준비한다. Python 3.9는 지원이 끝나 TruFor 전용 격리 환경에만 둔다. 설치 전 보안 검토와 업그레이드 계획이 필요하다.

서버 담당자가 쓰기 가능한 /srv/dundeuni 디렉터리와 접근을 제한한 archives 폴더를 준비한다. ZIP과 압축 해제본, 가상환경 4개와 pip 캐시가 함께 들어갈 디스크 공간을 확인한다. ZIP 파일명·바이트·SHA-256은 [archives.txt](../deploy/aws/archives.txt)를 따른다. AX31-Text.zip 대신 ax31-epoch31.zip도 같은 해시일 때만 허용한다. 팀원이 올린 A.X가 다르면 전달자와 버전부터 대조한다.

~~~bash
git rev-parse HEAD
nvidia-smi
df -h /srv/dundeuni
free -h
set -a
source deploy/aws/env.example
set +a
python3.11 deploy/aws/prepare.py /srv/dundeuni/archives "$MODEL_ROOT"
bash deploy/aws/setup.sh
~~~

prepare.py는 비어 있는 새 경로가 필요하다. 기존 디렉터리는 덮어쓰지 않는다. ZIP 해시와 추출 파일별 해시를 확인한 뒤 baseline, lab, text에 설치한다. STRIDE ZIP의 이전 서버 코드는 제외한다. 설치를 다시 시도할 때 압축 해제가 끝났다면 setup.sh만 다시 실행한다. 설치 중 패키지 인덱스에 접근해야 한다.

| 환경 | 모델과 장치 | Python | PyTorch |
|---|---|---|---|
| lab/.venv | STRIDE GPU, C21·F203 CPU | 3.11 | 2.5.1 cu118 |
| baseline/.venv/cure | PROBE CuRe GPU | 3.12 | 2.5.1 cu118 |
| baseline/.venv/trufor | TruFor GPU | 3.9 | 1.11.0 cu113 |
| text/.venv | A.X 31에폭 CPU | 3.12 | 2.9.1 CPU |

setup.sh는 GPU 환경마다 CUDA 텐서 생성과 pip check를 실행한다. 설치 후 검증만 반복하려면 bash deploy/aws/run.sh check를 실행한다. 이 단계는 가중치와 정책을 대조한다. 실제 로딩은 서버 시작 후 확인한다. TruFor는 가상환경 경로가 달라지면 버전 지문이 바뀐다. 배포 스크립트는 기존 가중치와 소스·설정·워커 해시가 일치할 때만 QA 버전과 연결한다. 운영체제 간 추론 결과는 별도로 비교한다.

## 서버 시작

터미널 3개에서 각각 아래를 실행한다. BE와 동일한 32자 이상 공백 없는 서비스 토큰을 입력한다. 비밀값을 파일이나 셸 기록에 남기지 않는다. 서비스 관리자를 쓰면 비밀 저장소에서 환경변수로 주입한다.

~~~bash
set -a
source deploy/aws/env.example
set +a
read -rsp 'AI_SERVICE_TOKEN ' AI_SERVICE_TOKEN
echo
export AI_SERVICE_TOKEN
~~~

1. 첫 번째 터미널에서 bash deploy/aws/run.sh text를 실행한다.
2. 두 번째 터미널에서 bash deploy/aws/run.sh image를 실행한다.
3. 세 번째 터미널에서 아래 검사를 실행한다. 모델 사전 로딩이 끝날 때까지 기다린다.

~~~bash
curl -fsS http://127.0.0.1:8767/healthz
curl -fsS http://127.0.0.1:8765/healthz
bash deploy/aws/run.sh smoke
~~~

8767에서 A.X의 status가 ready이고 device가 cpu인지 확인한다. 8765에서 CURE_STRIDE, ready, 두 분석 축과 residentModels의 CuRe·TruFor·C21·F203을 확인한다. STRIDE는 주 프로세스에 있다. smoke는 8765를 통해 정상·피싱 예시 2건의 판정도 확인한다. 각 서버는 루프백에만 바인딩한다. 워커 수를 늘리면 메모리 사용량이 증가한다.

같은 호스트에서 실행하는 BE는 AI_PROVIDER와 TEXT_AI_PROVIDER를 http로, AI_SERVER_BASE_URL과 AI_SERVICE_BASE_URL을 http://127.0.0.1:8765로 설정한다. 다른 호스트에서는 인증된 사설 연결이나 SSH 터널을 사용한다. 예를 들어 BE 호스트에서 다음 명령으로 포트를 전달한다.

~~~bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 "$SSH_TARGET"
~~~

SSH_TARGET은 접속 권한이 있는 계정과 호스트로 설정한다. 인터넷에 모델 포트를 공개하지 않는다. BE의 DUNDEUNI_RECHECK=1과 DUNDEUNI_RECHECK_POLICY_SHA256은 run.sh와 맞춘다. [화면 검사 정책](screen-qa-v3.md)은 로컬 평가 범위다. BE의 deadlineAt과 요청 제한 시간도 함께 확인한다. 앱의 사진 후보 탐지·요약·OCR 설정은 BE에서 확인한다.

## T4 검증과 복구

사전 로딩 전부터 별도 터미널에서 아래 수치를 기록한다. 프로세스 RSS 합계에는 공유 메모리가 중복될 수 있다. GPU 전체 사용량과 프로세스별 사용량을 구분한다.

~~~bash
watch -n 1 'free -m && nvidia-smi && ps -C python,python3.9,python3.11,python3.12 -o pid,comm,rss'
~~~

기존 12장만 담은 폴더를 사용한다. 실제 화면 캡처는 별도 폴더에 둔다. 경로를 바꾸는 것만으로 캡처가 생성되지는 않는다. 출력은 저장소 밖에 보관한다.

~~~bash
umask 077
bash deploy/aws/run.sh smoke --images /srv/dundeuni/qa12 > "$HOME/serial.jsonl"
bash deploy/aws/run.sh smoke --images /srv/dundeuni/qa12 --workers 2 > "$HOME/concurrent.jsonl"
bash deploy/aws/run.sh smoke --images /srv/dundeuni/captures --source SCREEN_CROP > "$HOME/screens.jsonl"
~~~

- 같은 커밋과 정책으로 로컬·AWS의 입력 SHA-256, 원본 또는 캡처 구분, 1차 판정, 재검사 단계와 최종 판정을 대조한다. 요청별 기본 기한은 15초다. --seconds로 변경할 수 있다. 정상·피싱 예시 판정 불일치, 요청 실패, 판단 불가가 있으면 종료 코드 1을 반환한다.
- 생성은 CuRe → C21, 변조는 STRIDE → TruFor → F203 순서로 조건에 따라 진행한다. 두 축의 재검사는 동시에 진행할 수 있다. 앞선 경고로 인한 SKIPPED와 NO_BUDGET, MEMORY_GUARD, TIMEOUT, FAILED를 구분한다. 12장 중 후속 단계 실행 건이 없으면 해당 단계까지 도달하는 QA 샘플로 추가 확인한다.
- DUNDEUNI_QA_TIMING=1일 때 요청 ID로 서버 로그의 CuRe·STRIDE 시간과 JSONL의 재검사 elapsedMs를 연결한다. 텍스트 ms는 프록시를 포함한 요청 시간이다. 연속·동시 실행별로 최고 RAM·VRAM, 처리 시간, HTTP 거절 건수와 오류를 기록한다.
- 격리된 QA에서 텍스트 서버를 중지해 프록시 실패를 확인하고 재시작 후 smoke를 반복한다. 이미지 서버도 재시작하고 두 healthz와 이미지 검사를 반복한다. OOM은 커널 로그와 GPU 사용량을 대조한다. 모델 장애 복구 테스트는 tests/test_stride_recovery.py와 tests/test_resident.py를 사용한다. 마지막으로 BE와 앱에서 동일 요청의 결과 카드와 기록을 확인한다.

## 배포 범위

A.X의 허용 범위는 저장소의 text-ai/ax31/config/serving.json과 사용 허가 기록을 확인한다. TruFor의 비영리 사용 조건, FUSED·MaskCLIP·CuRe 등 외부 코드와 가중치의 서비스 이용 및 재배포 권한은 각각 검토한다. [재검사 런타임](recheck-runtime.md)을 함께 참고한다. ZIP·데이터·토큰·서명 URL·실측 결과는 커밋에서 제외한다.
