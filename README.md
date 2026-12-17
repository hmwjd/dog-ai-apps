# 🍊 Orange3 로지스틱 회귀 예측 웹 앱

Orange3에서 학습하고 저장한 로지스틱 회귀 분류기(`LogisticRegressionClassifier`) 모델을 **Streamlit** 웹 앱으로 서빙하는 프로젝트입니다.  
단건 직접 입력 예측과 CSV 파일 업로드를 통한 일괄 예측을 모두 지원합니다.

---

## 📁 프로젝트 구조

```text
my-orange-streamlit-app/
├── app.py              # Streamlit 웹 앱 실행 코드
├── model.pkl           # Orange3에서 저장한 모델 파일
├── requirements.txt    # 배포용 Python 패키지 목록
└── README.md           # 프로젝트 안내 문서
```

---

## ✨ 주요 기능

- **모델 자동 호환 로드**
  - Orange3 래퍼 객체에서 내부 `scikit-learn` 모델(`skl_model`)을 추출해 사용합니다.
  - 순수 `scikit-learn` 모델(`.pkl`)을 직접 저장한 경우에도 동일하게 동작합니다.
- **단건 예측 (직접 입력)**
  - 특성(Feature) 값을 직접 입력하고 예측 클래스와 클래스별 확률 막대 그래프를 즉시 확인할 수 있습니다.
- **일괄 예측 (CSV 업로드)**
  - 여러 건의 데이터가 담긴 CSV 파일을 업로드해 한 번에 예측하고, 결과를 `predictions.csv`로 다운로드할 수 있습니다.

---

## 💻 로컬 실행 방법

1. **저장소 클론 및 폴더 이동**
   ```bash
   git clone <본인_저장소_URL>
   cd my-orange-streamlit-app
   ```

2. **필요한 패키지 설치**
   ```bash
   pip install -r requirements.txt
   ```

3. **Streamlit 앱 실행**
   ```bash
   streamlit run app.py
   ```
   실행 후 브라우저에서 자동으로 열리는 주소(`http://localhost:8501`)로 접속해 예측 기능을 테스트합니다.

---

## 🚀 Streamlit Community Cloud 배포 방법

1. GitHub 저장소에 `app.py`, `model.pkl`, `requirements.txt`, `README.md` 파일을 모두 업로드합니다.
   - 단, GitHub의 단일 파일 크기 제한(`100MB`)을 넘지 않는지 확인하세요.
2. [Streamlit Community Cloud](https://share.streamlit.io/)에 GitHub 계정으로 로그인합니다.
3. **Create app** 버튼을 클릭한 뒤 아래 항목을 선택합니다.
   - **Repository:** 업로드한 GitHub 저장소
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. **Deploy**를 눌러 배포가 완료되면 발급된 URL로 웹 앱에 접속할 수 있습니다.

---

## 🛠️ 참고 및 주의사항

- **특성 순서 및 이름:** CSV 일괄 예측 시 모델 학습에 사용된 특성 이름과 일치하면 자동으로 열을 정렬합니다. 이름이 다르면 앞쪽 열 순서대로 입력되므로 CSV 열 순서를 반드시 확인하세요.
- **모델 로드 오류 해결:** Orange3 GUI 환경과 클라우드 환경의 패키지 차이로 `pickle.load` 오류가 발생한다면, 로컬 환경에서 내부 `model.skl_model`만 따로 `pickle` 또는 `joblib`으로 다시 저장한 뒤 `model.pkl`을 교체하세요.