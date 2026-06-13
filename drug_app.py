import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os
import numpy as np
import time
import platform
import matplotlib.font_manager as fm

# --- 1. 페이지 초기 설정 ---
st.set_page_config(
    page_title="신약 개발 가치 판단 시스템",
    page_icon="💉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. 모던 테마 디자인 (CSS) ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #FDFDFD;
    }

    /* 입장 페이지 스타일 - 배경 패턴 및 입체감 추가 버전 */
    .landing-hero {
        text-align: center;
        padding: 100px 20px;
        color: white;
        border-radius: 20px;
        margin-bottom: 50px;
            
        background-color: #1B2631;
            
        /* 점 패턴을 위로, 그라데이션 배경을 아래로 순서 변경 */
        background-image: 
            radial-gradient(circle, rgba(255, 255, 255, 0.1) 1px, transparent 1px),
            radial-gradient(circle, rgba(255, 255, 255, 0.1) 1px, transparent 1px),
            linear-gradient(135deg, rgba(40, 55, 71, 0.9) 0%, rgba(27, 38, 49, 1) 100%);
            
        /* 순서에 맞춰 사이즈와 위치도 재배치 */
        background-size: 30px 30px, 30px 30px, 100% 100%;
        background-position: 0 0, 15px 15px, 0 0;
            
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }
    /* 카드 스타일 */
    .metric-card {
        background-color: #FFFFFF;
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #EAECEE;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    
    /* 분석 결과 하이라이트 */
    .status-box {
        padding: 20px;
        border-radius: 10px;
        font-weight: 600;
        margin: 10px 0;
        border-left: 5px solid;
    }

    /* 버튼 스타일 */
    .stButton>button {
        background-color: #1B2631;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #008080;
        border-color: #008080;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. 로직 및 데이터 로드 ---
@st.cache_resource
def load_assets():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'drug_model.pkl')
    scaler_path = os.path.join(current_dir, 'drug_scaler.pkl')
    data_path = os.path.join(current_dir, 'molecule_classification_dataset.csv')
    
    model, scaler, df = None, None, None
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
    except: pass 
    try:
        if os.path.exists(data_path): df = pd.read_csv(data_path)
        else:
            np.random.seed(42)
            df = pd.DataFrame({
                '분자량': np.random.uniform(150, 460, 100),
                '지용성_LogP': np.random.uniform(0, 5, 100),
                '극성_표면적': np.random.uniform(10, 250, 100),
                'cluster': np.random.choice([0, 1, 2, 3], 100) 
            })
    except: pass
    return model, scaler, df

model, scaler, df = load_assets()

# 군집 정의
cluster_info = {
    0: {"label": "표준 후보", "color": "#5D6D7E", "desc": "표준적인 물성을 가진 화합물입니다. 추가 스크리닝이 필요합니다."},
    1: {"label": "우수 후보", "color": "#008080", "desc": "우수한 약동학적 특성이 기대되는 최우선 개발 대상입니다."},
    2: {"label": "위험 후보", "color": "#CB4335", "desc": "물성이 불안정하거나 독성 위험이 있어 개발 시 주의가 필요합니다."},
    3: {"label": "표준 후보", "color": "#5D6D7E", "desc": "표준적인 물성을 가진 화합물입니다. 추가 스크리닝이 필요합니다."}
}

# --- 4. 세션 상태 관리 (입장 전/후) ---
if 'started' not in st.session_state:
    st.session_state.started = False

# --- 5. [입장 전 페이지] ---
if not st.session_state.started:
    st.markdown("""
        <div class="landing-hero">
            <h1 style='font-size: 3rem; margin-bottom: 10px;'>신약 개발 가치 판단 시스템</h1>
            <p style='font-size: 1.2rem; opacity: 0.8;'>분자 구조 분석 및 후보 화합물 평가</p>
            <p style='font-size: 0.9rem; margin-top: 20px;'>본 시스템은 머신러닝 알고리즘을 통해 화합물의 물리화학적 특성을 분석하고<br>군집화를 통해 최적의 신약 후보 물질을 선별합니다.</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1,1,1])
    with col2:
        if st.button("시스템 접속하기", use_container_width=True):
            st.session_state.started = True
            st.rerun()

# --- 6. [메인 분석 페이지] ---
else:
    # 사이드바
    with st.sidebar:
        st.markdown("### 변수 제어")
        
        mw = st.slider("분자량", 0.0, 1000.0, 410.0)
        logp = st.slider("지용성 (LogP)", -5.0, 15.0, 2.0)
        psa = st.slider("극성 표면적", 0.0, 500.0, 50.0)
        
        st.markdown("---")
        predict_btn = st.button("분석 실행", use_container_width=True)
        if st.button("처음으로 돌아가기"):
            st.session_state.started = False
            st.rerun()

    # 메인 레이아웃
    st.markdown("### 🧪화합물 평가")
    
    if not predict_btn:
        st.info("좌측 패널에서 슬라이더를 조절하여 값을 입력하고 '분석 실행' 버튼을 클릭하십시오.")
    else:
        with st.spinner("데이터 분석 중..."):
            time.sleep(0.4)
            
        if df is not None:
            cluster_num = 0 
            if model and scaler:
                new_data = pd.DataFrame([[mw, logp, psa]], columns=['분자량', '지용성_LogP', '극성_표면적'])
                scaled_data = scaler.transform(new_data)
                cluster_num = int(model.predict(scaled_data)[0])
            
            info = cluster_info.get(cluster_num)
            
            # 결과 표시
            col_res1, col_res2 = st.columns([1, 1.5])
            
            with col_res1:
                st.markdown(f"""
                    <div style="background-color: white; border: 1px solid #EAECEE; padding: 30px; border-radius: 15px;">
                        <p style="color: #7F8C8D; font-size: 0.9rem; margin-bottom: 5px;">최종 분석 결과</p>
                        <h2 style="color: #1B2631; margin-top: 0;">{cluster_num}번 군집</h2>
                        <div class="status-box" style="border-left-color: {info['color']}; background-color: {info['color']}10; color: {info['color']};">
                            {info['label']}
                        </div>
                        <p style="color: #566573; font-size: 0.95rem; margin-top: 15px; line-height: 1.6;">
                            <b>전문가 소견:</b><br>{info['desc']}
                        </p>
                    </div>
                """, unsafe_allow_html=True)
            
            with col_res2:
                # --- [수정] 자체 엔진 내부 및 시스템 폰트 강제 연결 로직 ---
                plt.rcParams['axes.unicode_minus'] = False
                
                if platform.system() == 'Windows':
                    plt.rc('font', family='Malgun Gothic')
                elif platform.system() == 'Darwin':
                    plt.rc('font', family='AppleGothic')
                else:
                    # Linux / Streamlit Cloud 서버 환경 타겟팅
                    linux_font_paths = [
                        '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
                        '/usr/share/fonts/nanum/NanumGothic.ttf',
                        '/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf'
                    ]
                    font_fixed = False
                    for path in linux_font_paths:
                        if os.path.exists(path):
                            fm.fontManager.addfont(path)
                            font_name = fm.FontProperties(fname=path).get_name()
                            plt.rc('font', family=font_name)
                            font_fixed = True
                            break
                    
                    if not font_fixed:
                        # 이미 로드된 폰트 리스트에서 나눔 찾기 시도
                        available_fonts = [f.name for f in fm.fontManager.ttflist]
                        if 'NanumGothic' in available_fonts:
                            plt.rc('font', family='NanumGothic')
                        elif 'NanumBarunGothic' in available_fonts:
                            plt.rc('font', family='NanumBarunGothic')
                
                # --- 그래프 생성 및 시각화 ---
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.scatter(df['분자량'], df['지용성_LogP'], c=df['cluster'], alpha=0.5)
                ax.scatter(mw, logp, c='black', s=300, marker='X')
                ax.set_xlabel('분자량')
                ax.set_ylabel('지용성_LogP')
                
                st.pyplot(fig)

    # 데이터베이스 섹션
    with st.expander("📂 원본 데이터 참조"):
        st.dataframe(df, use_container_width=True)

# 푸터
st.markdown("<br><p style='text-align: center; color: #ABB2B9; font-size: 0.8rem;'>© 2026 BioChem AI Platform. Confidential - Internal Use Only.</p>", unsafe_allow_html=True)
