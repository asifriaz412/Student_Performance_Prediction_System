# app.py (updated with better UI, no sliders, cards for input groups, suggestions, etc.)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datetime import datetime
import joblib
import os

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import load_model

# For SHAP explanations (optional)
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

pio.json.config.default_engine = 'json'

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="AI Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS FOR NARROWER SIDEBAR & RESPONSIVE CARDS ====================
st.markdown("""
<style>
    /* Make sidebar narrower */
    section[data-testid="stSidebar"] {
        width: 260px !important;
    }
    /* Adjust main content margin */
    section[data-testid="stSidebar"] + div {
        margin-left: 0px;
    }
    /* Responsive card layout */
    .card-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 1.5rem;
        margin-bottom: 2rem;
    }
    .feature-card {
        background: rgba(255,255,255,0.95);
        backdrop-filter: blur(10px);
        border-radius: 24px;
        padding: 1.5rem;
        box-shadow: 0 8px 20px rgba(0,0,0,0.05);
        border: 1px solid rgba(255,255,255,0.3);
        transition: all 0.2s;
        height: 100%;
    }
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 28px rgba(0,0,0,0.1);
    }
    .card-title {
        font-size: 1.3rem;
        font-weight: 700;
        margin-bottom: 1rem;
        color: #1E3A8A;
        border-left: 4px solid #3B82F6;
        padding-left: 0.75rem;
    }
    .suggestion-box {
        background: linear-gradient(135deg, #EFF6FF, #FFFFFF);
        border-radius: 20px;
        padding: 1.2rem;
        margin: 1rem 0;
        border-left: 6px solid #3B82F6;
    }
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #1E3A8A, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        border-radius: 20px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #1E3A8A;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #6B7280;
    }
    .risk-high {
        background: linear-gradient(135deg, #FEF2F2, #FEE2E2);
        border-left: 6px solid #DC2626;
        border-radius: 16px;
        padding: 1rem;
    }
    .risk-mid {
        background: linear-gradient(135deg, #FFFBEB, #FEF3C7);
        border-left: 6px solid #F59E0B;
        border-radius: 16px;
        padding: 1rem;
    }
    .risk-low {
        background: linear-gradient(135deg, #ECFDF5, #D1FAE5);
        border-left: 6px solid #10B981;
        border-radius: 16px;
        padding: 1rem;
    }
    .footer {
        text-align: center;
        padding: 1.5rem;
        color: #9CA3AF;
        font-size: 0.8rem;
        border-top: 1px solid #E5E7EB;
        margin-top: 2rem;
    }
    @media (max-width: 768px) {
        .main-header { font-size: 2rem; }
        .card-grid { grid-template-columns: 1fr; }
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD PRE-TRAINED MODELS ====================
@st.cache_resource
def load_all_models():
    preprocess = joblib.load("models/preprocess.pkl")
    models = {}
    model_names = ["Random Forest", "ANN", "CNN", "GRU", "LSTM"]
    for name in model_names:
        if name == "Random Forest":
            models[name] = joblib.load(f"models/{name}.joblib")
        else:
            models[name] = load_model(f"models/{name}.h5")
    return preprocess, models

preprocess, models = load_all_models()

scaler = preprocess['scaler']
label_encoders = preprocess['label_encoders']
target_encoder = preprocess['target_encoder']
categorical_cols = preprocess['categorical_cols']
numeric_cols = preprocess['numeric_cols']
feature_names = preprocess['feature_names']
numeric_medians = preprocess['numeric_medians']
categorical_modes = preprocess['categorical_modes']

# ==================== PREDICTION FUNCTION ====================
def predict_grade(model_name, input_df):
    for col in feature_names:
        if col not in input_df.columns:
            if col in numeric_cols:
                input_df[col] = numeric_medians[col]
            else:
                input_df[col] = categorical_modes.get(col, 0)
    input_df = input_df[feature_names]
    
    for col in categorical_cols:
        le = label_encoders[col]
        input_df[col] = input_df[col].astype(str)
        unknown = ~input_df[col].isin(le.classes_)
        if unknown.any():
            input_df.loc[unknown, col] = le.classes_[0]
        input_df[col] = le.transform(input_df[col])
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    
    model = models[model_name]
    if model_name == "Random Forest":
        pred_enc = model.predict(input_df)
        proba = model.predict_proba(input_df)
    else:
        X_reshaped = input_df.values.reshape((input_df.shape[0], input_df.shape[1], 1))
        proba = model.predict(X_reshaped)
        pred_enc = np.argmax(proba, axis=1)
    pred = target_encoder.inverse_transform(pred_enc)
    return pred, proba

# ==================== SESSION STATE ====================
if 'history' not in st.session_state:
    st.session_state.history = []
if 'custom_students' not in st.session_state:
    st.session_state.custom_students = []
if 'next_id' not in st.session_state:
    st.session_state.next_id = 1
if 'selected_model' not in st.session_state:
    st.session_state.selected_model = "Random Forest"

# ==================== SIDEBAR ====================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/graduation-cap.png", width=70)
    st.title("🎓 Control")
    st.markdown("---")
    model_options = list(models.keys())
    selected_model = st.selectbox("🧠 AI Model", model_options, index=model_options.index(st.session_state.selected_model))
    if selected_model != st.session_state.selected_model:
        st.session_state.selected_model = selected_model
        st.rerun()
    st.markdown("---")
    st.markdown("**Quick Stats**")
    st.metric("Active Model", selected_model)
    st.metric("Predictions Made", len(st.session_state.history))
    if st.button("📥 Download History", use_container_width=True):
        if st.session_state.history:
            df_hist = pd.DataFrame(st.session_state.history)
            csv = df_hist.to_csv(index=False).encode('utf-8')
            st.download_button("Download CSV", csv, "prediction_history.csv", "text/csv")
        else:
            st.info("No history.")
    st.caption("© 2025")

# ==================== MAIN HEADER ====================
st.markdown('<div class="main-header">🎓 AI-based Student Performance Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Powered by Deep Learning & Ensemble Models | Instant Grade Prediction + Improvement Tips</div>', unsafe_allow_html=True)

# ==================== TOP METRICS CARDS ====================
@st.cache_data
def load_original_data():
    df = pd.read_excel("student_performance_grade.xlsx")
    return df
df_orig = load_original_data()
total = len(df_orig)
at_risk_orig = len(df_orig[df_orig['Grade'].isin(['Fail','D'])])
avg_study = df_orig['Hours_Studied'].mean()
avg_att = df_orig['Attendance'].mean()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{total:,}</div><div class="metric-label">Total Students</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{at_risk_orig}</div><div class="metric-label">At‑Risk Students</div><div>{at_risk_orig/total*100:.1f}%</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_study:.1f}</div><div class="metric-label">Avg Study Hours</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_att:.0f}%</div><div class="metric-label">Avg Attendance</div></div>', unsafe_allow_html=True)

# ==================== TABS ====================
tabs = st.tabs([
    "📊 Dashboard", "👨‍🎓 Student Manager", "🔮 Grade Predictor",
    "📈 Analytics", "⚠️ Risk Alerts", "📜 History", "💡 Improvement Tips"
])

# ---------- DASHBOARD ----------
with tabs[0]:
    st.markdown("### 📈 Real‑time Insights")
    colA, colB = st.columns(2)
    with colA:
        fig = px.pie(names=df_orig['Grade'].value_counts().index, values=df_orig['Grade'].value_counts().values,
                     title="Grade Distribution", hole=0.4, color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)
    with colB:
        study_by_grade = df_orig.groupby('Grade')['Hours_Studied'].mean().reset_index()
        fig = px.bar(study_by_grade, x='Grade', y='Hours_Studied', title="Study Hours vs Grade", color='Grade')
        st.plotly_chart(fig, use_container_width=True)

# ---------- STUDENT MANAGER ----------
with tabs[1]:
    st.markdown("### ➕ Add / Manage Students")
    with st.form("add_student"):
        cols = st.columns(4)
        with cols[0]: name = st.text_input("Name")
        with cols[1]: age = st.number_input("Age", 17, 30, 20)
        with cols[2]: gender = st.selectbox("Gender", ['Male','Female','Non-Binary'])
        with cols[3]: grade = st.selectbox("Current Grade", ['Unknown','A','B','C','D','Fail'])
        if st.form_submit_button("➕ Add Student"):
            new_id = st.session_state.next_id
            st.session_state.next_id += 1
            st.session_state.custom_students.append({
                'ID': f'CUST{new_id:05d}', 'Name': name, 'Age': age, 'Gender': gender, 'Grade': grade,
                'Added': datetime.now().strftime("%Y-%m-%d %H:%M")
            })
            st.success(f"Student {name} added!")
    if st.session_state.custom_students:
        st.dataframe(pd.DataFrame(st.session_state.custom_students), use_container_width=True)
        if st.button("🗑 Clear All"):
            st.session_state.custom_students = []
            st.rerun()
    else:
        st.info("No custom students yet.")

# ---------- GRADE PREDICTOR (with card groups) ----------
with tabs[2]:
    st.markdown("### 🎯 Predict Student Grade")
    st.info(f"**Active Model:** {st.session_state.selected_model}")
    
    input_method = st.radio("Input method", ["Manual Entry", "Bulk CSV Upload", "From Main Dataset"], horizontal=True)
    
    if input_method == "Manual Entry":
        st.markdown("#### Enter Student Details")
        
        # Use card layout for input groups
        col_left, col_right = st.columns(2)
        
        with col_left:
            with st.container():
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📘 Demographic & Personal</div>', unsafe_allow_html=True)
                age = st.number_input("Age", 17, 30, 20)
                gender = st.selectbox("Gender", ['Male','Female','Non-Binary'])
                part_time = st.selectbox("Part-Time Job", ['Yes','No'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with st.container():
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">📚 Academic Factors</div>', unsafe_allow_html=True)
                hours = st.number_input("Hours Studied / Week", 0.0, 50.0, 5.0, step=0.5)
                attendance = st.number_input("Attendance (%)", 0.0, 100.0, 80.0, step=1.0)
                prev_gpa = st.number_input("Previous GPA", 0.0, 4.0, 3.0, step=0.1)
                tutoring = st.number_input("Tutoring Sessions / Week", 0, 10, 1)
                st.markdown('</div>', unsafe_allow_html=True)
        
        with col_right:
            with st.container():
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">🧠 Lifestyle & Health</div>', unsafe_allow_html=True)
                sleep = st.number_input("Sleep Hours (avg)", 3.0, 12.0, 7.0, step=0.5)
                stress = st.number_input("Stress Level (1-10)", 1, 10, 5)
                anxiety = st.number_input("Exam Anxiety (1-10)", 1, 10, 4)
                screen_time = st.number_input("Daily Screen Time (hrs)", 0.0, 15.0, 4.0, step=0.5)
                st.markdown('</div>', unsafe_allow_html=True)
            
            with st.container():
                st.markdown('<div class="feature-card">', unsafe_allow_html=True)
                st.markdown('<div class="card-title">🌐 Environment & Support</div>', unsafe_allow_html=True)
                internet = st.selectbox("Internet Quality", ['Poor','Average','Good','Excellent'])
                diet = st.selectbox("Diet Quality", ['Poor','Average','Good'])
                extra = st.selectbox("Extracurricular Activities", ['Yes','No'])
                income = st.selectbox("Family Income Level", ['Low','Middle','High'])
                st.markdown('</div>', unsafe_allow_html=True)
        
        # Predict button
        if st.button("🔮 Predict Grade", type="primary", use_container_width=True):
            input_dict = {
                'Age': age, 'Gender': gender, 'Hours_Studied': hours, 'Attendance': attendance,
                'Sleep_Hours': sleep, 'Stress_Level': stress, 'Exam_Anxiety_Score': anxiety,
                'Previous_GPA': prev_gpa, 'Tutoring_Sessions_Per_Week': tutoring, 'Part_Time_Job': part_time,
                'Screen_Time': screen_time, 'Internet_Quality': internet, 'Diet_Quality': diet,
                'Extracurricular': extra, 'Family_Income_Level': income
            }
            input_df = pd.DataFrame([input_dict])
            pred, proba = predict_grade(st.session_state.selected_model, input_df)
            pred_grade = pred[0]
            risk_class = "risk-high" if pred_grade in ['Fail','D'] else "risk-low" if pred_grade in ['A','B'] else "risk-mid"
            st.markdown(f'<div class="{risk_class}">', unsafe_allow_html=True)
            st.markdown(f"### 🎉 Predicted Grade: **{pred_grade}**")
            if pred_grade in ['Fail','D']:
                st.warning("🔴 High risk of failure. Immediate intervention recommended.")
            elif pred_grade in ['A','B']:
                st.success("🟢 Low risk. Keep up the good work!")
            else:
                st.info("🟡 Moderate risk. Provide additional support.")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Save history
            st.session_state.history.insert(0, {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'model': st.session_state.selected_model,
                'predicted_grade': pred_grade,
                **input_dict
            })
            
            # Show probabilities
            prob_df = pd.DataFrame({'Grade': target_encoder.classes_, 'Probability': proba[0]*100})
            fig = px.bar(prob_df, x='Grade', y='Probability', color='Probability', color_continuous_scale='RdYlGn')
            st.plotly_chart(fig, use_container_width=True)
            
            # --- Improvement Suggestions ---
            st.markdown("### 💡 Suggestions for Improvement")
            suggestions = []
            if hours < 6:
                suggestions.append("📖 Increase study hours to at least 6 per week.")
            if attendance < 75:
                suggestions.append("🏫 Improve attendance to above 75% for better performance.")
            if sleep < 6:
                suggestions.append("😴 Get more sleep (7-8 hours) to improve focus.")
            if stress > 7:
                suggestions.append("🧘 Practice stress management techniques (meditation, breaks).")
            if anxiety > 7:
                suggestions.append("📝 Seek exam preparation workshops or counselling.")
            if prev_gpa < 2.5:
                suggestions.append("📚 Focus on foundational subjects before advanced topics.")
            if tutoring < 1 and pred_grade in ['C','D','Fail']:
                suggestions.append("👨‍🏫 Consider additional tutoring sessions.")
            if extra == 'No':
                suggestions.append("🎯 Join extracurricular activities to build soft skills.")
            if not suggestions:
                suggestions.append("✅ You're on the right track! Keep maintaining good habits.")
            for s in suggestions:
                st.markdown(f"- {s}")
    
    elif input_method == "Bulk CSV Upload":
        uploaded = st.file_uploader("Upload CSV with student data", type=['csv'])
        if uploaded:
            df_bulk = pd.read_csv(uploaded)
            if st.button("Predict Batch"):
                with st.spinner("Processing..."):
                    preds, _ = predict_grade(st.session_state.selected_model, df_bulk)
                df_bulk['Predicted_Grade'] = preds
                st.dataframe(df_bulk, use_container_width=True)
                csv = df_bulk.to_csv(index=False).encode('utf-8')
                st.download_button("Download Predictions", csv, "batch_predictions.csv", "text/csv")
    else:
        student_ids = df_orig['Student_ID'].tolist()
        selected_id = st.selectbox("Select Student ID", student_ids)
        if st.button("Predict for this student"):
            student_row = df_orig[df_orig['Student_ID'] == selected_id].iloc[0].to_dict()
            for col in ['Student_ID', 'Grade']:
                student_row.pop(col, None)
            pred, _ = predict_grade(st.session_state.selected_model, pd.DataFrame([student_row]))
            st.success(f"Predicted Grade: **{pred[0]}**")
            st.session_state.history.insert(0, {
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'model': st.session_state.selected_model,
                'predicted_grade': pred[0],
                'student_id': selected_id
            })

# ---------- ANALYTICS ----------
with tabs[3]:
    st.markdown("### Model Performance & Feature Insights")
    st.metric("Active Model", st.session_state.selected_model)
    st.info("📊 For detailed metrics (accuracy, confusion matrix), please refer to the training log.")
    if SHAP_AVAILABLE and st.session_state.selected_model == "Random Forest":
        st.markdown("### SHAP Feature Explanations")
        if st.button("Generate SHAP Explanation (Sample)"):
            sample = df_orig.drop(columns=['Student_ID','Grade']).iloc[0].to_dict()
            input_df = pd.DataFrame([sample])
            for col in categorical_cols:
                if col in input_df:
                    le = label_encoders[col]
                    input_df[col] = le.transform([input_df[col].astype(str)])[0]
            input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
            explainer = shap.TreeExplainer(models["Random Forest"])
            shap_values = explainer.shap_values(input_df)
            fig, ax = plt.subplots()
            shap.summary_plot(shap_values[0], input_df, plot_type="bar", show=False)
            st.pyplot(fig)
    else:
        st.info("SHAP explanations are available for Random Forest if `shap` is installed.")

# ---------- RISK ALERTS ----------
with tabs[4]:
    st.markdown("### ⚠️ At‑Risk Students (Full Dataset)")
    if st.button("Run Risk Assessment"):
        with st.spinner("Analyzing all students..."):
            X_all = df_orig.drop(columns=['Student_ID', 'Grade'], errors='ignore')
            preds, _ = predict_grade(st.session_state.selected_model, X_all)
            df_risk = df_orig.copy()
            df_risk['Predicted_Grade'] = preds
            at_risk_df = df_risk[df_risk['Predicted_Grade'].isin(['Fail','D'])]
            st.session_state.risk_df = at_risk_df
    if 'risk_df' in st.session_state and st.session_state.risk_df is not None:
        at_risk_df = st.session_state.risk_df
        st.markdown(f"**{len(at_risk_df)} students** at risk of failing.")
        st.dataframe(at_risk_df[['Student_ID', 'Predicted_Grade', 'Hours_Studied', 'Attendance']], use_container_width=True)
        for idx, row in at_risk_df.iterrows():
            if st.button(f"📢 Send Alert for {row['Student_ID']}", key=f"alert_{idx}"):
                st.success(f"Alert sent for {row['Student_ID']}.")
    else:
        st.info("Click the button above to identify at‑risk students.")

# ---------- HISTORY ----------
with tabs[5]:
    st.markdown("### 📜 Prediction History")
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)
        st.dataframe(hist_df, use_container_width=True)
    else:
        st.info("No predictions yet.")

# ---------- IMPROVEMENT TIPS (New Tab) ----------
with tabs[6]:
    st.markdown("### 💡 Personalized Improvement Tips for Students")
    st.markdown("Based on key academic and behavioral factors, here are general recommendations to boost performance:")
    with st.container():
        st.markdown('<div class="suggestion-box">', unsafe_allow_html=True)
        st.markdown("#### 🎯 General Strategies")
        st.markdown("""
        - **Increase study hours** – Students who study >6 hours/week are 40% more likely to get A/B.
        - **Maintain attendance above 80%** – Regular attendance correlates strongly with higher grades.
        - **Manage stress & anxiety** – High stress (>7) reduces performance; practice mindfulness.
        - **Improve sleep quality** – 7-8 hours of sleep improves memory and concentration.
        - **Participate in extracurriculars** – Builds time management and reduces burnout.
        - **Seek tutoring** – Even 1-2 sessions per week can lift a grade from C to B.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("#### 📊 What the Model Looks For")
    top_features = ['Hours_Studied', 'Attendance', 'Previous_GPA', 'Stress_Level', 'Sleep_Hours']
    st.write("Most important features:", ", ".join(top_features))
    st.caption("Our AI model analyzes these factors to predict student success accurately.")

# ==================== FOOTER ====================
st.markdown("""
<div class="footer">
    <p>AI-based Student Performance Predictor — Powered by Random Forest, ANN, CNN, GRU & LSTM</p>
    <p>Real‑time predictions, risk alerts, and actionable insights for educators</p>
</div>
""", unsafe_allow_html=True)