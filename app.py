import pickle
import types
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import streamlit as st

st.set_page_config(
    page_title="로지스틱 회귀 분류기 웹 앱",
    page_icon="🍊",
    layout="wide",
)

APP_DIR = Path(__file__).parent


def find_default_model_file() -> Path | None:
    candidates = [
        APP_DIR / "dog.pkcls",
        APP_DIR / "model.pkl",
    ]
    for path in candidates:
        if path.exists():
            return path

    for ext in ("*.pkcls", "*.pkl", "*.joblib"):
        found = sorted(APP_DIR.glob(ext))
        if found:
            return found[0]
    return None


class _StubObject:
    """Orange3 등 외부 미설치 클래스를 안전하게 담기 위한 스텁 객체"""

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state

    def __reduce_ex__(self, protocol):
        return (_StubObject, ())


class _OrangeSafeUnpickler(pickle.Unpickler):
    """Orange3 패키지가 없는 환경에서도 내부 sklearn 모델/도메인 정보를 추출하는 Unpickler"""

    def find_class(self, module, name):
        if module == "numpy._core.numeric" and name == "_frombuffer":
            return _frombuffer_compat
        if module == "numpy._core.multiarray" and name == "scalar":
            return _scalar_compat
        if module.startswith("Orange"):
            return type(name, (_StubObject,), {})
        try:
            return super().find_class(module, name)
        except ModuleNotFoundError:
            return type(name, (_StubObject,), {})


def _frombuffer_compat(buf, dtype, shape, strides):
    arr = np.frombuffer(buf, dtype=np.dtype(dtype))
    if shape:
        arr = arr.reshape(shape)
    return arr


def _scalar_compat(dtype, raw_bytes):
    dt = np.dtype(dtype)
    return np.frombuffer(raw_bytes, dtype=dt, count=1)[0]


def _extract_sklearn_estimator(obj):
    """Orange3 래퍼 또는 스텁 객체에서 실제 예측 가능한 sklearn 모델을 추출/복원"""
    candidate = getattr(obj, "skl_model", obj)

    if hasattr(candidate, "predict") and hasattr(candidate, "coef_"):
        return candidate

    # 스텁으로 복원된 경우 coef_, intercept_, classes_로 LogisticRegression 재구성
    if hasattr(candidate, "coef_") and hasattr(candidate, "intercept_"):
        coef = np.asarray(candidate.coef_, dtype=float)
        intercept = np.asarray(candidate.intercept_, dtype=float)
        classes = (
            np.asarray(candidate.classes_)
            if hasattr(candidate, "classes_")
            else np.arange(coef.shape[0] if coef.ndim > 1 and coef.shape[0] > 1 else 2)
        )

        clf = LogisticRegression()
        clf.classes_ = classes
        clf.coef_ = coef if coef.ndim == 2 else coef.reshape(1, -1)
        clf.intercept_ = intercept.ravel()
        clf.n_features_in_ = clf.coef_.shape[1]
        return clf

    raise ValueError("모델 객체에서 예측 가능한 분류기 정보를 찾을 수 없습니다.")


def _extract_feature_names(obj, clf) -> list[str]:
    domain = getattr(obj, "domain", None)
    attrs = getattr(domain, "attributes", None)
    if attrs:
        names = []
        for idx, attr in enumerate(attrs):
            attr_name = getattr(attr, "_name", None) or getattr(attr, "name", None)
            names.append(str(attr_name) if attr_name else f"n{idx}")
        if names:
            return names

    if hasattr(clf, "feature_names_in_"):
        return [str(x) for x in clf.feature_names_in_]

    n_features = getattr(clf, "n_features_in_", None)
    if n_features is not None:
        return [f"n{i}" for i in range(int(n_features))]

    raise ValueError("입력 특성 개수를 확인할 수 없습니다.")


@st.cache_resource
def load_model_from_bytes(raw_bytes: bytes):
    try:
        obj = pickle.loads(raw_bytes)
    except ModuleNotFoundError:
        import io

        obj = _OrangeSafeUnpickler(io.BytesIO(raw_bytes)).load()

    clf = _extract_sklearn_estimator(obj)
    feature_names = _extract_feature_names(obj, clf)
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

default_file = find_default_model_file()

with st.sidebar:
    st.header("모델 파일")
    uploaded_model = st.file_uploader(
        "모델 파일 직접 업로드 (.pkcls, .pkl)",
        type=["pkcls", "pkl", "joblib"],
    )

model_bytes = None
source_label = None

if uploaded_model is not None:
    model_bytes = uploaded_model.getvalue()
    source_label = uploaded_model.name
elif default_file is not None:
    model_bytes = default_file.read_bytes()
    source_label = default_file.name

if model_bytes is None:
    st.error("저장소에서 `.pkcls` 또는 `.pkl` 모델 파일을 찾을 수 없습니다.")
    st.info("`dog.pkcls` 또는 `model.pkl` 파일을 `app.py`와 같은 폴더에 두거나 사이드바에서 업로드해 주세요.")
    st.stop()

try:
    clf, feature_names = load_model_from_bytes(model_bytes)
except Exception as e:
    st.error(f"모델 로드 중 오류가 발생했습니다: {e}")
    st.stop()

with st.sidebar:
    st.divider()
    st.header("모델 정보")
    st.write(f"- **불러온 파일:** `{source_label}`")
    st.write(f"- **모델 타입:** `{type(clf).__name__}`")
    st.write(f"- **입력 특성 수:** `{len(feature_names)}개`")
    if hasattr(clf, "classes_"):
        st.write(f"- **분류 클래스:** `{list(clf.classes_)}`")

tab1, tab2 = st.tabs(["직접 입력(단건 예측)", "CSV 파일 업로드(일괄 예측)"])

with tab1:
    st.write("특성 값을 입력한 뒤 **예측하기** 버튼을 누르세요.")
    input_values = []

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
