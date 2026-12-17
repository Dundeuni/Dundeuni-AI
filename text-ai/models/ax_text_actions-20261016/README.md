# A.X 텍스트 위험 분류기 — 기존 BE API 기본 모델

- 기반 모델: skt/A.X-Encoder-base (ModernBERT 계열 encoder)
- 로컬 버전: ax_text_actions-20261016
- 구조: encoder → attention mask를 적용한 평균 풀링 → projection → 위험 2분류 head / 행동 유형 보조 head
- 행동 유형 수: 6. 설명 생성 LLM이 아니며 보조 점수를 검증된 사기 근거로 반환하지 않습니다.
- 입력: 한 요청의 본문·문장 주변 구간. 토큰 최대 384, stride 64. URL·전화번호 원문을 임의 삭제하지 않습니다.
- 판단: 기본 high=0.5, low=0.3 및 OCR/영역/문맥 품질 정책. 점수는 보정 전 분류 점수입니다.
- 파일 크기: 299,871,272 bytes
- 가중치 SHA-256: `9aedad1ee1d7b1f77e928360cea2cc067312c31da62d27bedaff3fff20f6f8e4`

이 Git 폴더에는 가중치를 포함하지 않습니다. 기존 학습 가중치는 별도 전달 자산으로 보존하고 MODEL_ASSETS.json의 SHA-256으로 확인합니다. 새 학습·양자화·가중치 변경은 하지 않았습니다. 기존 학습 설정은 action_metadata.json에 있습니다. 학습 원문·평가 캡처는 포함하지 않았습니다. 최신 연구 비교 기준인 single-screen-20261017 모델과 혼동하지 않습니다.

기반 모델 출처와 모델카드 버전은 THIRD_PARTY_NOTICES.md에 기록했습니다. LICENSE.txt는 기반 모델카드가 연결하는 SKT 원본 라이선스입니다. 그 파일의 SKT 저작권 고지는 원본 고지이며 이 로컬 미세 조정 결과 전체를 SKT가 제작·보증한다는 뜻이 아닙니다. 기반 모델에 위험/행동 head를 추가하고 별도 학습한 파생 가중치임을 명시합니다. 학습 자료의 별도 권리나 출시 성능을 보장하지 않습니다.

실행 시 별도로 받은 동일 버전 모델 폴더를 AI_TEXT_MODEL_DIR에 지정합니다. 공개 기반 모델의 가중치는 위험/행동 head가 추가된 이 미세 조정 가중치를 대신할 수 없습니다. 자세한 절차는 docs/WEIGHTS_SETUP.md를 참고합니다.
