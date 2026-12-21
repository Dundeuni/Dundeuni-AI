# C21과 F203

로컬에서 확인한 Python 3.11, PyTorch 2.5.1+cu118 환경의 패키지를 requirements.txt에 기록했다. 특징 추출과 F203 신경망 학습에는 CUDA가 필요하다. 아래 경로는 이 문서가 있는 디렉터리를 기준으로 한다. 각 스크립트는 자기 폴더에 중간 파일을 쓰므로 원본 실험 폴더와 분리한다.

## 입력과 의존성

- FORENSICS_DATA_ROOT는 데이터 루트다. 기본값은 inputs다. forensics/imaging.py에서 이미지 형식과 크기를 확인하고 EXIF 방향을 적용한다.
- C21은 models/community_forensics 아래의 config.json과 model.safetensors를 읽는다. 원본 모델은 OwensLab commfor-model-384이며 리비전은 v3의 prepare.py에 기록했다.
- F203은 vendor/fused, vendor/openai_clip, vendor/opensdi와 MaskCLIP 의존성인 research/improvement_v56_maskclip/deps를 사용한다. IMDLBenCo 0.1.45를 설치하거나 IMDLBENCO_DIR에 IMDLBenCo 패키지 폴더를 지정한다. FORENSICS_FUSED_SOURCE 아래 weights/FUSED에 open_clip_pytorch_model.bin, fused_opensdi.pth, fused_sofake.pth를 둔다. 기본 루트는 inputs다. MaskCLIP 파일은 models/maskclip/MaskCLIP_sd15_20241109_08_53_19.pth다.
- 입력 목록은 비공개 자료다. 행에는 이미지 경로, 그룹, 레이블, 분할, 해시가 들어간다. 원본 이미지와 함께 준비한다. 외부 코드는 제공처에서 받고 검증한 가중치만 사용한다.

## C21 실행 순서

research/improvement_v1/manifest.json과 데이터 루트의 runs/20261102_cure_preprocess_ablation/input_manifest.json이 필요하다. AIGI, OpenFake, WildRF 후보에서 기존 분할과 겹치는 그룹과 픽셀을 제외한다. 학습 이미지 1,200장에 원본, JPEG 90, JPEG 85, 시드로 정한 JPEG 60~95를 적용한다. 보정용 120장은 원본과 JPEG 90·85를 쓴다. 고정된 인코더에서 특징을 얻고 학습 분할의 평균과 표준편차로 정규화한다. 로지스틱 분류기를 학습하고 development 분할로 설정을 선택한다.

```bash
python -m pip install -r requirements.txt
python research/improvement_v3_generation/prepare.py
python research/improvement_v3_generation/extract.py
python research/improvement_v3_generation/train.py
```

산출물은 research/improvement_v3_generation/frozen_head.json이다.

## F203 실행 순서

아래 v번호는 research/improvement_v번호_이름 폴더를 가리킨다. 예를 들어 v40은 improvement_v40_larger_dev다. 각 단계의 기존 입력을 사용하는 경우 해당 단계의 검증 파일과 같은 실행에서 가져와야 한다.

| 순서 | 스크립트 | 처리 내용 |
| --- | --- | --- |
| 1 | v40, v45의 prepare.py | 기존 그룹과 수동 검사 샘플을 제외하고 목록 작성 |
| 2 | v4의 extract.py에 improvement_v40_larger_dev, improvement_v45_targeted_data를 각각 인자로 전달 | 원본과 JPEG 90·85에서 FUSED 특징 추출 |
| 3 | v56 extract.py → v53 train.py | MaskCLIP 특징 결합, 원본과 압축본의 차이에 페널티를 적용해 maskclip_frozen.json 저장 |
| 4 | v57 register_split.py → prepare.py → v4 extract.py improvement_v57_exposed_diagnostic → v57 extract_maskclip.py → v60 extract.py | 추가 자료를 그룹 기준으로 분할하고 두 모델의 특징 추출 |
| 5 | v61 train.py → v65 extract.py → v71 prepare.py → v71 train.py | 잔차 보정 학습, 임베딩 추출, 쌍 단위 보정 학습 |
| 6 | v74 extract.py → v75 prepare_baseline.py → v78 register.py → v78 extract.py | 공간 특징과 v71 출력 연결, 추가 데이터 분할 |
| 7 | v80 prepare.py → v80 train.py | 1,536차원 특징과 기존 로짓으로 문맥 보정 학습 |

필요한 비공개 입력은 다음과 같다.

- 데이터 루트의 manual_exclusions.json과 runs/20261102_three_models_five_datasets/manifest.json, research 아래 v4·v13·v29·v41과 fresh_partial 및 해당 v2·v4·v5·v6·v7의 manifest.json. 각 스크립트에 지정된 분할과 파일 해시를 확인한다.
- v57은 v56의 fresh_verification.json을 확인한다. v78은 v72의 fresh_verification.json, independent_readback.json, fresh_scores_cuda.jsonl을 읽어 v71의 샘플별 로짓을 가져온다. 이 자료는 저장소에 포함하지 않았다. 해당 파일이 없으면 그 단계부터 다시 만들 수 없다. 기존 v78의 등록·특징 자료를 사용한다면 v71 해시와 일치해야 한다.
- v80은 v75와 v78의 baseline.jsonl, v65·v74·v78의 특징 캐시와 검증 기록, v71 헤드가 필요하다. v80의 prepare.py가 현재 소스와 입력으로 prelaunch_lock.json을 만든다. 다른 실행의 잠금 파일을 복사하지 않는다.

최종 추론에는 v80, v71, v61의 frozen.json이 모두 필요하다. 원본 경로와 해시는 [재검사 실행 문서](../../docs/recheck-runtime.md)와 [배포 모델 목록](../../recheck_runtime/models.json)을 참고한다. 학습 과정에서 만든 헤드에는 후보 선택 기록이 들어갈 수 있어 저장소에서 제외한다.
