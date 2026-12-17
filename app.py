import io
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
import streamlit as st

st.set_page_config(
    page_title="사진 업로드 강아지 품종 판별 웹앱",
    page_icon="🐶",
    layout="wide",
)

APP_DIR = Path(__file__).parent


def find_model_file() -> Path | None:
    for name in ("dog.pkcls", "model.pkl"):
        p = APP_DIR / name
        if p.exists():
            return p
    for ext in ("*.pkcls", "*.pkl", "*.joblib"):
        found = sorted(APP_DIR.glob(ext))
        if found:
            return found[0]
    return None


def find_dataset_file() -> Path | None:
    for ext in ("*.csv", "*.xlsx"):
        found = sorted(APP_DIR.glob(ext))
        if found:
            return found[0]
    return None


class _StubObject:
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
    candidate = getattr(obj, "skl_model", obj)

    if hasattr(candidate, "predict") and hasattr(candidate, "coef_"):
        return candidate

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


@st.cache_resource
def load_model_from_bytes(raw_bytes: bytes):
    try:
        obj = pickle.loads(raw_bytes)
    except ModuleNotFoundError:
        obj = _OrangeSafeUnpickler(io.BytesIO(raw_bytes)).load()

    clf = _extract_sklearn_estimator(obj)
    n_features = int(getattr(clf, "n_features_in_", 628))
    classes = list(getattr(clf, "classes_", []))
    return clf, n_features, classes


def image_to_feature_vector(img: Image.Image, target_dim: int) -> np.ndarray:
    """업로드된 이미지를 모델 입력 차원(예: 628)에 맞는 수치 특징 벡터로 변환"""
    rgb = img.convert("RGB").resize((64, 64))
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    # RGB 채널 축소(16x16x3 = 768) + 색상 히스토그램(3*16 = 48) 결합 후 타겟 차원으로 정렬
    small = np.asarray(img.convert("RGB").resize((16, 16)), dtype=np.float32).flatten() / 255.0
    hist_parts = []
    for c in range(3):
        h, _ = np.histogram(arr[:, :, c], bins=16, range=(0.0, 1.0))
        h = h.astype(np.float32)
        if h.sum() > 0:
            h /= h.sum()
        hist_parts.append(h)
    combined = np.concatenate([small] + hist_parts)

    if len(combined) >= target_dim:
        vec = combined[:target_dim]
    else:
        vec = np.pad(combined, (0, target_dim - len(combined)), mode="constant")

    return vec.reshape(1, -1).astype(np.float64)


def load_reference_dataset(uploaded_csv, default_csv: Path | None) -> pd.DataFrame | None:
    if uploaded_csv is not None:
        if uploaded_csv.name.endswith(".xlsx"):
            return pd.read_excel(uploaded_csv)
        return pd.read_csv(uploaded_csv)
    if default_csv is not None and default_csv.exists():
        if default_csv.suffix == ".xlsx":
            return pd.read_excel(default_csv)
        return pd.read_csv(default_csv)
    return None


def map_label_with_dataset(pred_label, df_ref: pd.DataFrame | None) -> str:
    """데이터셋에 라벨 매핑 열(예: label/class/breed/품종명)이 있으면 함께 표시"""
    if df_ref is None or df_ref.empty:
        return str(pred_label)

    # 예측값이 데이터셋의 행 인덱스나 코드 열과 일치하는지 탐색
    for candidate_col in df_ref.columns:
        col_str = candidate_col.lower()
        if any(k in col_str for k in ("breed", "품종", "label", "class", "name", "이름")):
            # 숫자 인덱스 형태인 경우
            try:
                idx = int(pred_label)
                if candidate_col != df_ref.columns[-1] and 0 <= idx < len(df_ref):
                    return f"{pred_label} ({df_ref.iloc[idx][candidate_col]})"
            except (ValueError, TypeError):
                pass
    return str(pred_label)


st.title("🐶 사진 업로드 품종 판별 웹앱")
st.caption("강아지 사진을 업로드하면 데이터셋과 학습된 모델(`dog.pkcls`)을 바탕으로 품종을 판별합니다.")

default_model = find_model_file()
default_dataset = find_dataset_file()

with st.sidebar:
    st.header("1. 모델 파일 설정")
    uploaded_model = st.file_uploader(
        "모델 파일 (.pkcls, .pkl)",
        type=["pkcls", "pkl", "joblib"],
    )

    st.header("2. 품종 데이터셋 설정")
    uploaded_dataset = st.file_uploader(
        "참조 데이터셋 업로드 (.csv, .xlsx)",
        type=["csv", "xlsx"],
    )

model_bytes = None
model_name = None
if uploaded_model is not None:
    model_bytes = uploaded_model.getvalue()
    model_name = uploaded_model.name
elif default_model is not None:
    model_bytes = default_model.read_bytes()
    model_name = default_model.name

if model_bytes is None:
    st.error("모델 파일(`dog.pkcls` 또는 `model.pkl`)을 찾을 수 없습니다.")
    st.stop()

try:
    clf, n_features, classes = load_model_from_bytes(model_bytes)
except Exception as e:
    st.error(f"모델 로드 오류
