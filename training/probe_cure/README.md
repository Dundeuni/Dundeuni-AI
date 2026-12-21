# PROBE CuRe

학습 환경은 Windows, Python 3.12.14, PyTorch 2.5.1+cu118, CUDA 11.8이었다. requirements.txt는 로컬 패키지 버전이다. CuRe의 모델과 공식 전처리 모듈은 별도로 설치한다. 이 절차는 팀이 구현한 SD 2.1 기반 추가 학습이다.

## 입력

PROBE_ROOT를 학습용 작업 폴더의 절대 경로로 지정한다. 지정하지 않으면 이 문서가 있는 폴더를 쓴다. 아래 경로는 작업 폴더 기준이다.

- third_party/CuRe/cure 및 third_party/CuRe/weights/cure_adapter.pt
- weights/CuRe/PE-Core-L14-336.pt, weights/adaptation_SD14/vgg19-dcbb9e9d.pth
- weights/PROBE_SD21_base 아래 unet, vae, scheduler, tokenizer, text_encoder. SD 2.1 저장소와 리비전은 [protocol.json](protocol.json)에 기록했다.
- data/cure_probe_sd21_512/captions_train2014.json과 COCO train2014 이미지. 준비 스크립트는 캐시에 없는 COCO 파일을 내려받는다.
- runs/20261010_probe_cure 아래 train, validation, calibration, evaluation 각각의 *_manifest.json, runs/20261016_gapl_screen_finetune/train_manifest.json 및 목록이 가리키는 이미지. 각 행의 경로와 SHA-256이 일치해야 한다.

## 순서

이 문서가 있는 폴더에서 실행한다. 첫 네 줄은 초기 512장 단계다. 이전 생성기 상태와 원본·프롬프트 목록, 생성 이미지 512장을 갖고 있다면 expand_data.py부터 시작한다.

```powershell
python -m pip install -r requirements.txt
python research/cure_probe_sd21/prepare.py
python research/cure_probe_sd21/generator.py --preflight
python research/cure_probe_sd21/generator.py
python research/cure_probe_sd21_2048/expand_data.py
python research/cure_probe_sd21_2048/initialize.py
python research/cure_probe_sd21_2048/detector.py preflight
python research/cure_probe_sd21_2048/generator.py --preflight
python research/cure_probe_sd21_2048/generator.py
python research/cure_probe_sd21_2048/detector.py audit
python research/cure_probe_sd21_2048/detector.py train
```

initialize.py는 최초 한 번만 실행한다. 이전 생성기와 옵티마이저 상태를 복사해 1,536장을 추가 생성한다. 중단 뒤에는 해당 단계만 재시작한다. 중복 검사는 파일·픽셀 해시와 지각 해시를 사용한다. 검출기에는 기존 실사와 생성 이미지, COCO 실사와 PROBE 생성 이미지를 각 2,048장씩 넣는다. 투영 행렬과 평균, 분류 헤드는 고정하고 인코더를 학습한다. 산출물은 runs/20261020_cure_probe_sd21_2048/encoder_detector.pt다. 제출용 설정 파일은 학습 항목만 남겨 원본과 해시가 다르다.
