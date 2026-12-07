# 반도체 수율 이상 감지 및 원인 분석 (IT종합설계)

## 폴더 구조
```
secom_project/
├── data/                    # SECOM 원본 (UCI)
│   ├── secom.data
│   └── secom_labels.data
├── output/                  # 결과물 (노트북 실행 시 자동 생성)
│   ├── secom_clean.csv      # 라벨 + 정제 센서 562개 (모델 학습용 표)
│   ├── label.csv            # Lot 번호, 정상/불량, 측정 시각
│   ├── missing_log.csv      # 센서별 결측률과 제거 여부
│   ├── preprocess_log.csv   # 센서별 학습 중앙값, 상수 여부, 모델 사용 여부
│   ├── baseline_results.csv # 기준선 성능표
│   ├── anomaly_scores.csv   # 검증 Lot별 방법별 점수 (관리도·랜덤포레스트·LightGBM·TabPFN)
│   ├── method_comparison.csv# 방법별 비교표 (같은 경고 48개 기준)
│   ├── cost_sensitivity.csv # 9가지 비용 경우별 방법별 최소 총비용
│   ├── alert_tiers.csv      # Lot별 3단계 경고 등급 + 원인 분석 모델 이름·점수
│   ├── cause_candidates.csv # 경고 Lot별 원인 후보 상위 3개와 신뢰도 등급 (6주차 리포트 입력)
│   ├── sensor_cpk.csv       # 센서별 Cpk (규격 = 학습 구간 정상 평균 ± 4σ 가정)
│   ├── injection_test.csv   # 이상 주입 테스트 결과
│   ├── sensor_count.csv     # 센서 수(10~440개)별 총비용
│   ├── core_sensors.csv     # 핵심 센서 30개 (SPC 관리한계 설계 입력)
│   ├── out_of_limit.csv     # 경고 Lot별 관리한계 이탈 센서
│   ├── reports.csv          # 경고 Lot 점검 리포트와 근거 검사 결과
│   ├── checker_test.csv     # 근거 검사기 시험 결과
│   ├── spc_design.csv       # SPC 관리한계 설계 15가지(σ 3종 × k 5종)의 경보·불량·총비용
│   └── fig*.png             # 보고서용 그림
├── week1_data_load.ipynb        # 1주차 (1) 데이터 탐색·결측 처리
├── week1_part2_baseline.ipynb   # 1주차 (2) 시간순 분할·불균형 대응·기준선 모델
├── week3_model_compare.ipynb    # 3주차 모델별 비교 (관리도·랜덤포레스트·LightGBM·TabPFN v2)
├── week4_cost_matrix.ipynb      # 4주차 비용 매트릭스·민감도 분석·원인 분석 모델 선택·3단계 경고
├── week5_root_cause.ipynb       # 5주차 경고 Lot 원인 분석·신뢰도 등급·이상 주입·핵심 센서 수
├── spc_limit_design.ipynb       # SPC 관리한계 설계 (σ 종류 × 한계 폭을 비용으로 비교)
├── week6_llm_report.ipynb       # 6주차 LLM 점검 리포트·근거 검사기
├── app.py                       # Streamlit 대시보드 (비용 판단·경고 Lot·Lot 상세·SPC 한계 설계)
├── requirements.txt             # 대시보드 배포용 패키지 목록 (Streamlit Cloud)
└── .gitignore                   # GitHub에 올리지 않을 파일 (API 키 등)
```

## 실행 환경
- conda 환경: **project6** (Python 3.11)
- 편집·실행: **VS Code** (확장: Python, Jupyter)

## 실행 방법
1. **Anaconda Prompt** (처음 한 번만)
   ```
   conda create -n project6 python=3.11
   conda activate project6
   pip install pandas numpy matplotlib scikit-learn shap streamlit jupyter ipykernel
   pip install lightgbm tabpfn
   ```
   `tabpfn`은 PyTorch를 함께 설치해서 10~30분 걸릴 수 있습니다. TabPFN v2는 토큰이 필요 없고, 첫 실행 때 모델 파일을 인터넷에서 내려받습니다.
   라이브러리를 추가로 설치할 때도 `conda activate project6` 후 `pip install ...`
   LLM 리포트(6주차): `pip install -U google-genai` 후, [Google AI Studio](https://aistudio.google.com/app/apikey)에서 받은 **무료 Gemini 키**를 프로젝트 폴더의 `api_key.txt`에 한 줄로 저장합니다. **이 파일은 제출·공유하지 않습니다.** 키가 없거나 호출이 실패하면 템플릿 리포트로 대체됩니다.
2. **VS Code**
   - `파일 → 폴더 열기 → secom_project` (Restricted Mode가 뜨면 Manage → Trust)
   - 노트북 오른쪽 위 **Select Kernel → Python Environments → project6**
   - 첫 번째 코드 셀(환경 확인)의 출력 경로에 `envs\project6`가 있는지 확인 후, 위에서부터 순서대로 실행
   - 중간에 꼬이면 **Restart → Run All**
3. **대시보드** : Anaconda Prompt에서 `conda activate project6` → `cd` 로 `secom_project` 폴더 이동 → `streamlit run app.py` → 브라우저에서 확인 (종료: Ctrl+C)
   - 노트북 실행 순서: `week1_data_load` → `week1_part2_baseline` → `week3_model_compare` → `week4_cost_matrix` → `week5_root_cause` → `spc_limit_design` → `week6_llm_report` → 대시보드 (각 노트북은 앞 노트북이 `output`에 저장한 파일을 읽음)

## 대시보드 웹 배포 (Streamlit Community Cloud, 무료)
대시보드는 `output` 폴더의 CSV만 읽고 LLM을 직접 부르지 않으므로, **API 키 없이** 배포됩니다.
1. 노트북을 모두 실행해 `output` 폴더를 최신 결과로 만듭니다.
2. GitHub에 새 저장소를 만들고 이 폴더 전체를 올립니다. `.gitignore` 때문에 `api_key.txt`는 자동으로 빠집니다. **올리기 전에 저장소 목록에 `api_key.txt`가 없는지 꼭 확인하세요.**
3. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** → 저장소 선택, Main file path = `app.py` → **Deploy**.
4. 생성된 `https://○○○.streamlit.app` 주소를 보고서에 적습니다.
   - 12시간 동안 접속이 없으면 앱이 잠듭니다. 처음 들어가면 나오는 버튼(Yes, get this app back up)을 누르면 1~2분 뒤 열립니다.

## 데이터 출처
UCI Machine Learning Repository — SECOM (https://archive.ics.uci.edu/dataset/179/secom), CC BY 4.0

## 진행 상황
| 주차 | 내용 | 산출물 | 상태 |
|---|---|---|---|
| 1주 | 데이터 탐색, 결측 처리, 정제 데이터 저장 | 정제 데이터(CSV), 그림 | ✅ |
| 1주 | 시간순 분할, 불균형 대응, 기준선 모델 | 기준선 성능표 | ✅ |
| 3주 | 관리도 Lot 점수, 랜덤포레스트·LightGBM·TabPFN v2 비교 | 방법별 점수, 비교표 | ✅ |
| 4주 | 비용 매트릭스, 경고 기준, 민감도 분석, 원인 분석 모델 선택, 3단계 경고 | 비용 곡선, 경고 등급 | ✅ |
| 5주 | 경고 Lot 원인 분석(SHAP·관리도·Cpk), 원인 신뢰도 등급, 이상 주입 테스트, 핵심 센서 수 | 원인 후보 목록, 핵심 센서 | ✅ |
| 6주 | LLM 점검 리포트, 근거 검사기, Streamlit 대시보드 | 리포트, 대시보드 | ✅ |
| 추가 | SPC 관리한계 설계 (장기·하루 안·단기 σ × 2~4σ, 총비용 비교) | 한계 설계 비교표 | ✅ |
