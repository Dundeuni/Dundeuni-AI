# STRIDE

로컬 배포 파일 training-weighted-mask.pt에서 epoch 값 8을 확인했다. 아래는 해당 헤드를 학습하는 명령이다. 학습 당시의 전체 환경과 실행 인자는 별도 확인이 필요하다. PyTorch와 torchvision은 CUDA 환경에 맞춰 설치하고 requirements-runpod.txt를 적용한다.

- volume에는 training.json, validation.json, testing.json, opensdi-20epoch/latest.pth와 convnext.safetensors를 둔다. latest.pth는 배포용 tgif-epoch20.pth와 같은 TGIF_SHA를 사용한다.
- JSON 각 행은 이미지 경로, 마스크 경로, 종류 순서다. 내보낸 경로에서 /tmp를 제거한 상대 경로를 data 아래에서 찾는다. 실사, SD2 편집, Firefly 편집의 장면 번호가 분할을 넘나드는지 검사한다.
- source에는 eval/opensdi.py 및 fused/model/decoder.py가 있는 외부 코드를 둔다. out은 실행별로 비운 작업 폴더를 사용한다.

이 폴더에서 아래 예시 경로를 실제 경로로 바꿔 실행한다.

```bash
python -m pip install -r requirements-runpod.txt
python stride_train.py audit --volume /volume --data /data --out /out
python stride_train.py train --volume /volume --data /data --out /out --source /source --split training --arms weighted-mask --epochs 8
```

experiment.py에서 이미지를 512×512로 변환하고 정규화한다. stride_train.py는 마스크에 최근접 보간을 적용한다. model.py에서 고정된 모델의 특징을 추출한다. 학습할 때 --prepare-only를 추가하면 특징 캐시까지만 생성한다. 최종 파일은 /out/training-weighted-mask.pt다. 체크포인트와 검증 기록은 Git에 넣지 않는다.
