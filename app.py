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

# 오렌지3 학습 데이터의 클래스 번호(0.0, 1.0, 2.0, 3.0...)에 맞춰 실제 품종명을 입력하세요.
BREED_MAP = {
    0: "골든 리트리버",
    1: "푸들",
    2: "말티즈",
    3: "시바견",
    # 필요한 만큼 추가하세요.
}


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


def format_breed_name(raw_label, df_ref: pd.DataFrame | None = None) -> str:
    """예측된 숫자 클래스(예: 3.0)를 BREED_MAP 또는 데이터셋의 품종 이름으로 변환"""
    try:
        num_val = float(raw_label)
        int_val = int(num_val)
    except (ValueError, TypeError):
        num_val = None
        int_val = None

    if int_val is not None:
        if int_val in BREED_MAP:
            return BREED_MAP[int_val]
        if num_val in BREED_MAP:
            return BREED_MAP[num_val]

    if df_ref is not None and not df_ref.empty and int_val is not None:
        for col in df_ref.columns:
            if any(k in col.lower() for k in ("breed", "품종", "label", "class", "name", "이름")):
                if 0 <= int_val < len(df_ref):
                    candidate = str(df_ref.iloc[int_val][col]).strip()
                    if candidate and not candidate.replace(".", "", 1).isdigit():
                        return candidate

    return str(raw_label)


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
    st.error(f"모델 로드 오류: {e}")
    st.stop()

df_dataset = None
dataset_name = "없음"
try:
    df_dataset = load_reference_dataset(uploaded_dataset, default_dataset)
    if uploaded_dataset is not None:
        dataset_name = uploaded_dataset.name
    elif default_dataset is not None:
        dataset_name = default_dataset.name
except Exception as e:
    st.warning(f"데이터셋을 불러오는 중 경고가 발생했습니다: {e}")

with st.sidebar:
    st.divider()
    st.subheader("현재 로드된 정보")
    st.write(f"- **모델:** `{model_name}` (특성 `{n_features}`개)")
    st.write(f"- **데이터셋:** `{dataset_name}`")
    if classes:
        mapped_classes = [format_breed_name(c, df_dataset) for c in classes]
        st.write(f"- **분류 품종:** `{mapped_classes}`")

col_left, col_right = st.columns([1, 1.2])

with col_left:
    st.subheader("📷 사진 업로드")
    uploaded_photo = st.file_uploader(
        "품종을 판별할 강아지 사진을 선택하세요",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_photo is not None:
        image = Image.open(uploaded_photo)
        st.image(image, caption=f"업로드된 사진: {uploaded_photo.name}", use_container_width=True)

with col_right:
    st.subheader("🔍 품종 판별 결과")
    if uploaded_photo is None:
        st.info("왼쪽에서 강아지 사진을 업로드하면 품종 판별을 시작합니다.")
    else:
        if st.button("품종 판별하기", type="primary"):
            X_img = image_to_feature_vector(image, n_features)
            pred = clf.predict(X_img)[0]
            breed_name = format_breed_name(pred, df_dataset)

            st.success(f"**판별된 품종:** `{breed_name}` (모델 출력값: `{pred}`)")

            if hasattr(clf, "predict_proba"):
                probs = clf.predict_proba(X_img)[0]
                cls_labels = classes if classes else [f"class_{i}" for i in range(len(probs))]
                prob_df = pd.DataFrame(
                    {
                        "품종": [format_breed_name(c, df_dataset) for c in cls_labels],
                        "예측 확률": probs,
                    }
                ).sort_values("예측 확률", ascending=False)

                st.dataframe(prob_df, use_container_width=True, hide_index=True)
                st.bar_chart(prob_df.set_index("품종")["예측 확률"])

            if df_dataset is not None and not df_dataset.empty:
                numeric_cols = df_dataset.select_dtypes(include=[np.number]).columns.tolist()
                if len(numeric_cols) >= min(n_features, 5):
                    use_dim = min(len(numeric_cols), X_img.shape[1])
                    ref_mat = df_dataset[numeric_cols[:use_dim]].to_numpy(dtype=np.float64)
                    query_vec = X_img[0, :use_dim]
                    dists = np.linalg.norm(ref_mat - query_vec, axis=1)
                    top_idx = int(np.argmin(dists))
                    st.markdown("#### 📊 데이터셋 내 가장 유사한 샘플")
                    st.dataframe(df_dataset.iloc[[top_idx]], use_container_width=True, hide_index=True)

if df_dataset is not None and not df_dataset.empty:
    with st.expander("📁 연결된 데이터셋 미리보기"):
        st.write(f"총 `{len(df_dataset)}행 × {df_dataset.shape[1]}열`")
        st.dataframe(df_dataset.head(20), use_container_width=True)
