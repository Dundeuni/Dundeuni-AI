# 화면 검사 QA 정책 v3

[화면 검사 정책](screen-qa-v3.json)은 PROBE CuRe와 STRIDE를 사용하는 로컬 QA용이다. 기본 정책과 기존 [평가 정책](image-recheck-evaluation.json)은 유지한다. 요청의 sourceType으로 검사 경로를 선택한다. 파일 형식이나 이미지 내용으로 경로를 추정하지 않는다.

| 단계 | IMAGE | SCREEN_CROP |
| --- | ---: | ---: |
| 생성 1차 PROBE CuRe | 0.5 | 0.5 |
| 생성 2차 C21 | 0.3486612502326957 | 0.31 |
| 변조 1차 STRIDE | 0.9994966983795166 | 0.9994966983795166 |
| 변조 2차 TruFor | 0.754942536354065 | 0.75 |
| 변조 3차 F203 | 0.7955088638577664 | 0.83 |

각 단계에서 점수가 임계값 이상이면 해당 축의 검사를 끝내고 의심 신호를 반환한다. 1차 결과는 그대로 둔다. BE는 정책 해시와 요청 정보를 검증하고 recheck.axes.generation 및 recheck.axes.manipulation의 finalDecision과 warningModel을 확인한다. AI가 앱의 종합 등급을 직접 결정하지 않는다.

- 모든 필수 단계가 임계값 미만이면 해당 축의 NO_CLEAR_GENERATION_SIGNAL 또는 NO_CLEAR_MANIPULATION_SIGNAL을 반환한다.
- 시간 부족, 모델 실패, 미설정 등으로 검사가 끝나지 않으면 해당 축은 INCONCLUSIVE다. 다른 축의 의심 신호는 유지한다.
- F203은 이 정책에서 상주 워커로 실행한다. 응답 여유 시간을 뺀 뒤 5,500ms와 워커가 측정한 최소 실행 시간을 모두 초과해야 한다. 미충족 시 NO_BUDGET으로 기록한다. BE의 요청 제한 시간은 별도 설정이다.

## 로컬 QA에 적용

[모델과 워커](recheck-runtime.md)를 준비하고 AI 저장소 루트에서 기존 서버 시작 전에 설정한다. 서버 실행 옵션은 cure-stride 모드와 PROBE 체크포인트를 사용한다.

~~~powershell
$env:DUNDEUNI_RECHECK = "1"
$env:DUNDEUNI_PRELOAD = "1"
$env:DUNDEUNI_RECHECK_EVALUATION = "1"
$env:DUNDEUNI_RECHECK_POLICY = (Resolve-Path "docs/screen-qa-v3.json").Path
$env:DUNDEUNI_RECHECK_POLICY_SHA256 = "7f12816863911d0266267fc17e98dc2ad0bde57ecdbb44fdbfc6e5a379753b03"
if ((Get-FileHash $env:DUNDEUNI_RECHECK_POLICY -Algorithm SHA256).Hash -ne $env:DUNDEUNI_RECHECK_POLICY_SHA256) {
    throw "QA policy SHA-256 mismatch"
}
~~~

BE도 DUNDEUNI_RECHECK=1과 동일한 DUNDEUNI_RECHECK_POLICY_SHA256을 사용한다. 기존 v3 파일과 해시가 같으면 변경할 필요가 없다. 로컬 평가 플래그가 없거나 해시가 다르면 서버는 이 정책의 임계값을 적용하지 않는다. 설정 변경 후 서버를 다시 실행하고 /healthz의 ready와 residentModels 항목을 모두 확인한다.

## 검증

저장소 루트에서 python -m pytest -q tests/test_screen_qa_policy.py tests/test_recheck.py 를 실행한다. 실제 앱에서는 같은 장면을 파일로 선택하고 화면에서 캡처한 뒤 각 요청의 sourceType, policyHash, stages, finalDecision을 확인한다. 화면 캡처로 픽셀이 바뀌면 점수도 달라질 수 있다.
