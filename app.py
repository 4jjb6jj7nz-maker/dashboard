# 반도체 수율 이상 감지 · 점검 대시보드
# 실행: Anaconda Prompt에서  conda activate project6  →  cd 프로젝트 폴더  →  streamlit run app.py
#
# 📘 Streamlit 기본 문법
#   st.title("글")        제목            st.metric("이름", 값)   큰 숫자 카드
#   st.dataframe(표)      표 보여주기      st.tabs([...])          탭 나누기
#   st.number_input(...)  숫자 입력칸      st.selectbox(...)       목록에서 고르기
#   입력값이 바뀌면 이 파일 전체가 위에서부터 다시 실행되어 화면이 새로 그려집니다.

import numpy as np
import pandas as pd
import streamlit as st

OUT_DIR = "output"
ALL_METHODS = {
    "관리도": "score_control",
    "랜덤포레스트": "score_rf",
    "LightGBM": "score_lgbm",
    "TabPFN": "score_tabpfn",
}
MODEL_KO = {"RandomForest": "랜덤포레스트", "LightGBM": "LightGBM"}

st.set_page_config(page_title="수율 이상 감지 대시보드", layout="wide")


# ---------- 데이터 불러오기 (한 번 읽으면 기억해 둠) ----------
@st.cache_data
def load():
    data = {
        "scores": pd.read_csv(f"{OUT_DIR}/anomaly_scores.csv"),
        "tiers": pd.read_csv(f"{OUT_DIR}/alert_tiers.csv"),
        "cause": pd.read_csv(f"{OUT_DIR}/cause_candidates.csv"),
        "ool": pd.read_csv(f"{OUT_DIR}/out_of_limit.csv"),
        "reports": pd.read_csv(f"{OUT_DIR}/reports.csv"),
    }
    try:
        data["spc"] = pd.read_csv(f"{OUT_DIR}/spc_design.csv")      # SPC 한계 설계 (없어도 나머지는 동작)
    except FileNotFoundError:
        data["spc"] = None
    return data
# 📘 @st.cache_data : 파일을 매번 다시 읽지 않도록 결과를 기억해 두는 표시


try:
    d = load()
except FileNotFoundError as e:
    st.error(f"필요한 파일이 없습니다: {e.filename}\n\n주차별 노트북(1→6주차)을 순서대로 먼저 실행하세요.")
    st.stop()

scores, tiers, cause, ool, reports, spc = (d[k] for k in ["scores", "tiers", "cause", "ool", "reports", "spc"])
METHODS = {name: col for name, col in ALL_METHODS.items() if col in scores.columns}   # 실행된 방법만
MODEL = MODEL_KO.get(tiers["model"].iloc[0], tiers["model"].iloc[0])                  # 원인 분석 모델
y = scores["defect"].values
N, D = len(y), int(y.sum())


def best_alert(score, ratio):
    """4주차와 같은 계산: 총비용이 가장 낮은 경고 수와 그때의 총비용·잡은 불량 (점검비 1 단위)"""
    order = np.argsort(-score, kind="stable")
    caught = np.concatenate([[0], np.cumsum(y[order])])
    costs = (D - caught) * ratio + np.arange(N + 1)
    k = int(costs.argmin())
    return k, float(costs[k]), int(caught[k])


# ---------- 화면 ----------
st.title("반도체 수율 이상 감지 · 점검 대시보드")
st.caption(f"SECOM 검증 구간 {N} Lot (불량 {D}건) · 비용을 고려한 이상 감지 및 원인 분석 · "
           f"비교 방법: {', '.join(METHODS)} · 원인 분석 모델: {MODEL}")

tab_cost, tab_lots, tab_detail, tab_spc = st.tabs(
    ["① 비용 판단", "② 경고 Lot", "③ Lot 상세", "④ SPC 한계 설계"])

# ① 비용 판단 ---------------------------------------------------------------
with tab_cost:
    st.subheader("점검비·폐기비에 따른 최적 경고 기준")
    c1, c2 = st.columns(2)
    insp = c1.number_input("점검비 (만 원 / Lot)", min_value=1, max_value=100, value=10, step=1)
    scrap = c2.number_input("폐기비 (만 원 / Lot)", min_value=1, max_value=1000, value=200, step=10)
    ratio = scrap / insp
    no_model = min(D * ratio, N) * insp
    st.write(f"폐기비 ÷ 점검비 = **{ratio:.1f}배** · 모델 없이 가장 싼 방법의 총비용 = **{no_model:,.0f}만 원**")

    rows = []
    for name, col in METHODS.items():
        k, cost, caught = best_alert(scores[col].values, ratio)
        rows.append({"방법": name, "최적 경고 수": k, "잡은 불량": f"{caught}/{D}",
                     "총비용(만 원)": round(cost * insp), "절감(만 원)": round(no_model - cost * insp)})
    table = pd.DataFrame(rows).sort_values("총비용(만 원)")
    best = table.iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("가장 싼 방법", best["방법"] if best["절감(만 원)"] > 0 else "모델 없음")
    m2.metric("총비용", f"{best['총비용(만 원)']:,}만 원", f"-{best['절감(만 원)']:,}만 원 (모델 없음 대비)",
              delta_color="inverse")
    m3.metric("경고할 Lot 수", f"{best['최적 경고 수']}개")
    st.dataframe(table, hide_index=True, width="stretch")
    if best["절감(만 원)"] <= 0:
        st.info("이 비용 조건에서는 어떤 방법도 '모델 없음'보다 싸지 않습니다. 폐기비가 점검비보다 충분히 클 때부터 경고가 이득입니다.")

# ② 경고 Lot -----------------------------------------------------------------
with tab_lots:
    st.subheader(f"3단계 경고 ({MODEL}, 4주차 기준)")
    st.caption("즉시 점검 = 폐기비가 점검비의 10배여도 점검 이득 · 관찰 = 20배일 때 점검 이득 · 정상 = 그 외")
    counts = tiers["tier"].value_counts()
    a, b, c = st.columns(3)
    a.metric("즉시 점검", f"{counts.get('즉시 점검', 0)}개")
    b.metric("관찰", f"{counts.get('관찰', 0)}개")
    c.metric("정상", f"{counts.get('정상', 0)}개")

    pick = st.multiselect("등급 선택", ["즉시 점검", "관찰", "정상"], default=["즉시 점검", "관찰"])
    first = cause[cause["rank"] == 1][["lot_id", "sensor", "grade"]].rename(
        columns={"sensor": "1순위 원인 후보", "grade": "신뢰도 등급"})
    view = (tiers[tiers["tier"].isin(pick)]
            .merge(first, on="lot_id", how="left")
            .sort_values("score", ascending=False)
            [["lot_id", "ts", "tier", "score", "1순위 원인 후보", "신뢰도 등급", "control_count"]]
            .rename(columns={"lot_id": "Lot", "ts": "측정 시각", "tier": "경고 등급",
                             "score": "불량 점수", "control_count": "관리한계 이탈 센서 수"}))
    st.dataframe(view, hide_index=True, width="stretch")
    st.caption("실제 검사 결과(불량 여부)는 현장에서는 경고 시점에 알 수 없으므로 표시하지 않았습니다.")

# ③ Lot 상세 -----------------------------------------------------------------
with tab_detail:
    st.subheader("Lot 상세 — 원인 후보와 점검 리포트")
    lot_options = reports["lot_id"].tolist()
    lot = st.selectbox("Lot 선택 (점검 리포트가 있는 Lot)", lot_options,
                       format_func=lambda x: f"Lot {x} · {reports.set_index('lot_id').loc[x, 'tier']}")
    t = tiers.set_index("lot_id").loc[lot]
    r = reports.set_index("lot_id").loc[lot]

    x1, x2, x3 = st.columns(3)
    x1.metric("경고 등급", t["tier"])
    x2.metric(f"불량 점수 ({MODEL})", f"{t['score']:.3f}")
    x3.metric("관리한계 이탈 센서 수", int(t["control_count"]))

    left, right = st.columns(2)
    with left:
        st.markdown("**원인 후보 (신뢰도 등급 순)**")
        cand = cause[cause["lot_id"] == lot][["rank", "sensor", "grade", "shap_top", "out_of_limit", "low_cpk", "z", "cpk"]]
        cand = cand.rename(columns={"rank": "순위", "sensor": "센서", "grade": "등급", "shap_top": "SHAP 상위",
                                    "out_of_limit": "관리도 이탈", "low_cpk": "Cpk<1.0", "z": "벗어난 정도(σ)", "cpk": "Cpk"})
        st.dataframe(cand, hide_index=True, width="stretch")
        st.caption("A = SHAP·관리도·Cpk 세 근거 일치 · B = 두 근거 · C = 한 근거")
    with right:
        st.markdown("**관리한계 이탈 센서 (모델이 놓친 원인 확인용)**")
        st.dataframe(ool[ool["lot_id"] == lot][["sensor", "z"]].rename(columns={"sensor": "센서", "z": "벗어난 정도(σ)"}),
                     hide_index=True, width="stretch")

    st.markdown("**점검 리포트 (초안)**" + ("  · LLM 생성" if r["source"] == "LLM" else "  · 템플릿 생성"))
    st.markdown(r["report"])
    if r["check_pass"]:
        st.success("근거 검사 통과 — 리포트의 센서·숫자·등급이 모두 근거 데이터에 있습니다.")
    else:
        st.warning(f"근거 검사 경고 — {r['issues']}  → 사람이 먼저 검토하세요.")
    with st.expander("LLM에 준 근거 데이터 보기"):
        st.text(r["evidence"])

# ④ SPC 한계 설계 ---------------------------------------------------------------
with tab_spc:
    st.subheader("SPC 관리한계 설계 — 어떤 산포로, 몇 σ로 한계를 잡을 것인가")
    if spc is None:
        st.warning("spc_limit_design.ipynb 노트북을 먼저 실행하세요 (output/spc_design.csv 필요).")
    else:
        st.caption(f"핵심 센서 30개(상위 20개 이상이면 전체 440개와 총비용이 비슷 → 30개 사용) 중 하나라도 관리한계(중심선 ± k·σ)를 넘으면 경보 · 비용은 ① 탭의 입력값 "
                   f"(점검비 {insp}만 원, 폐기비 {scrap}만 원 = {ratio:.1f}배)으로 계산")
        sp = spc.copy()
        sp["총비용(만 원)"] = ((D - sp["caught"]) * ratio + sp["alerts"]) * insp
        order = ["장기 σ", "하루 안 σ", "단기 σ"]

        best_spc = sp.sort_values("총비용(만 원)").iloc[0]
        model_cost = best_alert(tiers["score"].values, ratio)[1] * insp
        base3 = sp[(sp["sigma"] == "장기 σ") & (sp["k"] == 3)].iloc[0]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("가장 싼 설계", f"{best_spc['sigma']} · {best_spc['k']}σ")
        s2.metric("그 설계의 총비용", f"{best_spc['총비용(만 원)']:,.0f}만 원")
        s3.metric("기본 슈하트(장기 σ · 3σ)", f"{base3['총비용(만 원)']:,.0f}만 원")
        s4.metric(f"모델 없음 / {MODEL}", f"{no_model:,.0f} / {model_cost:,.0f}만 원")

        st.markdown("**총비용 (만 원) — σ 종류 × 한계 폭 k**")
        grid = sp.pivot(index="sigma", columns="k", values="총비용(만 원)").loc[order].round(0)
        grid.columns = [f"{k}σ" for k in grid.columns]
        st.dataframe(grid, width="stretch")

        st.markdown("**경보 Lot 수 (괄호: 잡은 불량)**")
        sp["경보(불량)"] = sp["alerts"].astype(str) + " (" + sp["caught"].astype(str) + ")"
        grid2 = sp.pivot(index="sigma", columns="k", values="경보(불량)").loc[order]
        grid2.columns = [f"{k}σ" for k in grid2.columns]
        st.dataframe(grid2, width="stretch")

        st.info("같은 데이터·같은 3σ라도 σ를 어떤 묶음으로 계산하느냐에 따라 경보 Lot이 크게 달라집니다 "
                "(장기 99 · 하루 안 194 · 단기 310). 관례적인 3σ가 아니라 비용 구조에 맞춰 σ와 k를 골라야 합니다.")
        st.caption("장기 σ = 학습 구간 정상 Lot 전체 표준편차 · 하루 안 σ = 같은 날 Lot끼리의 합동 표준편차 · "
                   "단기 σ = 이웃 Lot 차이 평균 ÷ 1.128 (I-MR). 검증 구간에서 고른 결과라 실제보다 조금 좋게 나올 수 있습니다.")
