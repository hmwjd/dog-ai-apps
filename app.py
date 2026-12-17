import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Orange3 로지스틱 회귀 예측 앱",
    page_icon="🍊",
    layout="wide",
)

MODEL_PATH = Path(__file__).parent / "dog.pkcls"


@st.cache_resource
def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"모델 파일을 찾을 수 없습니다: {model_path}")

    with open(model_path, "rb") as f:
        obj = pickle.load(f)

    # Orange3 Classifier 래퍼인 경우 내부 sklearn 모델 추출
    if hasattr(obj, "skl_model") and obj.skl_model is not None:
        clf = obj.skl_model
    else:
        clf = obj

    if not hasattr(clf, "predict"):
        raise ValueError("예측 메서드(predict)가 없는 모델 객체입니다.")

    feature_names = None
    if hasattr(obj, "domain") and getattr(obj.domain, "attributes", None):
        feature_names = [attr.name for attr in obj.domain.attributes]
    elif hasattr(clf, "feature_names_in_"):
        feature_names = list(clf.feature_names_in_)
    elif hasattr(clf, "n_features_in_"):
        feature_names = [f"feature_{i}" for i in range(clf.n_features_in_)]
    else:
        raise ValueError("입력 특성 개수를 확인할 수 없습니다.")

    return clf, feature_names


def render_prediction(clf, X: np.ndarray):
    preds = clf.predict(X)
    st.subheader("예측 결과")

    if len(preds) == 1:
        st.success(f"**예측 클래스:** `{preds[0]}`")
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)[0]
            classes = getattr(clf, "classes_", [f"class_{i}" for i in range(len(probs))])
            prob_df = pd.DataFrame({"클래스": classes, "확률": probs})
            col1, col2 = st.columns([1, 2])
            with col1:
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
            with col2:
                st.bar_chart(prob_df.set_index("클래스")["확률"])
    else:
        result_df = pd.DataFrame(X, columns=[f"x_{i}" for i in range(X.shape[1])])
        result_df.insert(0, "예측_결과", preds)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(X)
            classes = getattr(clf, "classes_", [f"class_{i}" for i in range(probs.shape[1])])
            for idx, cls_name in enumerate(classes):
                result_df[f"확률_{cls_name}"] = probs[:, idx]
        st.dataframe(result_df, use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="예측 결과 CSV 다운로드",
            data=csv_bytes,
            file_name="predictions.csv",
            mime="text/csv",
        )


st.title("🍊 로지스틱 회귀 분류기 웹 앱")
st.caption("Orange3에서 학습한 로지스틱 회귀 모델을 Streamlit으로 서빙합니다.")

try:
    clf, feature_names = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"모델 로드 중 오류가 발생했습니다: {e}")
    st.info(
        "팁: Orange3에서 저장한 객체가 환경 차이로 열리지 않는다면, "
        "로컬 환경에서 `model.skl_model`만 `pickle` 또는 `joblib`으로 다시 저장해 보세요."
    )
    st.stop()

with st.sidebar:
    st.header("모델 정보")
    st.write(f"- **모델 타입:** `{type(clf).__name__}`")
    st.write(f"- **입력 특성 수:** `{len(feature_names)}개`")
    if hasattr(clf, "classes_"):
        st.write(f"- **분류 클래스:** `{list(clf.classes_)}`")

tab1, tab2 = st.tabs(["직접 입력(단건 예측)", "CSV 파일 업로드(일괄 예측)"])

with tab1:
    st.write("특성 값을 입력한 뒤 **예측하기** 버튼을 누르세요.")
    input_values = []

    # 특성이 많을 경우 4열 그리드로 배치
    cols_per_row = 4
    for start in range(0, len(feature_names), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for offset, feat_name in enumerate(feature_names[start : start + cols_per_row]):
            with row_cols[offset]:
                val = st.number_input(
                    label=feat_name,
                    value=0.0,
                    step=0.1,
                    format="%.4f",
                    key=f"input_{feat_name}",
                )
                input_values.append(val)

    if st.button("예측하기", type="primary"):
        X_single = np.array([input_values], dtype=float)
        render_prediction(clf, X_single)

with tab2:
    st.write(f"모델과 동일한 순서의 특성 열(`{len(feature_names)}개`)이 포함된 CSV 파일을 업로드하세요.")
    uploaded_file = st.file_uploader("CSV 파일 선택", type=["csv"])

    if uploaded_file is not None:
        df_in = pd.read_csv(uploaded_file)
        st.write("업로드 데이터 미리보기", df_in.head())

        # 특성 열 이름이 일치하면 해당 순서로 정렬, 아니면 앞 N개 열 사용
        if all(col in df_in.columns for col in feature_names):
            X_batch = df_in[feature_names].to_numpy(dtype=float)
        else:
            if df_in.shape[1] < len(feature_names):
                st.error(
                    f"CSV 열 개수({df_in.shape[1]})가 모델 요구 특성 수({len(feature_names)})보다 적습니다."
                )
                st.stop()
            st.warning(
                "특성 이름이 정확히 일치하지 않아 앞쪽 열 순서대로 입력합니다. "
                "열 순서를 반드시 확인하세요."
            )
            X_batch = df_in.iloc[:, : len(feature_names)].to_numpy(dtype=float)

        if st.button("일괄 예측 실행", type="primary"):
            render_prediction(clf, X_batch)
