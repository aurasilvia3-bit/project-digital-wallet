import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Dashboard Analisis & Prediksi LTV FinTech",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Dashboard Analisis & Prediksi Customer Lifetime Value (LTV) FinTech")
st.markdown(
    "Aplikasi interaktif berbasis **CRISP-DM** untuk mengeksplorasi data dompet digital, "
    "memprediksi **Customer Lifetime Value (LTV)** (Regresi), dan mengklasifikasikan "
    "**Tingkat Penerimaan Aplikasi** (Klasifikasi & Confusion Matrix)."
)

# --- MEMUAT DATA ---
@st.cache_data
def load_data(file_source):
    return pd.read_csv(file_source)

st.sidebar.header("📂 Pengaturan Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Unggah file CSV (opsional, default: digital_wallet_ltv_dataset.csv)",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = load_data(uploaded_file)
    else:
        df = load_data("digital_wallet_ltv_dataset.csv")
except FileNotFoundError:
    st.error("File `digital_wallet_ltv_dataset.csv` tidak ditemukan. Silakan unggah file CSV melalui sidebar di sebelah kiri.")
    st.stop()

# --- MELATIH MODEL (DI-CACHE AGAR CEPAT) ---
@st.cache_resource
def train_models(data):
    # 1. Model Regresi (Target: LTV)
    X_reg = data.drop(columns=["Customer_ID", "LTV"])
    y_reg = data["LTV"]

    cat_cols_reg = ["Location", "Income_Level", "App_Usage_Frequency", "Preferred_Payment_Method"]
    num_cols_reg = [c for c in X_reg.columns if c not in cat_cols_reg]

    prep_reg = ColumnTransformer([
        ("num", StandardScaler(), num_cols_reg),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_reg),
    ])

    X_tr_reg, X_te_reg, y_tr_reg, y_te_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    lr_pipe = Pipeline([("prep", prep_reg), ("model", LinearRegression())])
    rf_reg_pipe = Pipeline([
        ("prep", prep_reg),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    lr_pipe.fit(X_tr_reg, y_tr_reg)
    rf_reg_pipe.fit(X_tr_reg, y_tr_reg)

    reg_metrics = []
    for name, pipe in [("Linear Regression", lr_pipe), ("Random Forest Regressor", rf_reg_pipe)]:
        pred = pipe.predict(X_te_reg)
        reg_metrics.append({
            "Model": name,
            "R2 Score": round(r2_score(y_te_reg, pred), 4),
            "MAE": round(mean_absolute_error(y_te_reg, pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_te_reg, pred)), 2)
        })

    # Feature Importance Regresi
    feat_names = rf_reg_pipe.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(
        rf_reg_pipe.named_steps["model"].feature_importances_,
        index=feat_names
    ).sort_values(ascending=False)

    # 2. Model Klasifikasi (Target: App_Usage_Frequency == Daily)
    X_cls = data.drop(columns=["Customer_ID", "App_Usage_Frequency"])
    y_cls = (data["App_Usage_Frequency"] == "Daily").astype(int)

    cat_cols_cls = ["Location", "Income_Level", "Preferred_Payment_Method"]
    num_cols_cls = [c for c in X_cls.columns if c not in cat_cols_cls]

    prep_cls = ColumnTransformer([
        ("num", StandardScaler(), num_cols_cls),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols_cls),
    ])

    X_tr_cls, X_te_cls, y_tr_cls, y_te_cls = train_test_split(
        X_cls, y_cls, test_size=0.2, stratify=y_cls, random_state=42
    )

    rf_cls_pipe = Pipeline([
        ("prep", prep_cls),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])
    rf_cls_pipe.fit(X_tr_cls, y_tr_cls)
    y_pred_cls = rf_cls_pipe.predict(X_te_cls)

    cls_acc = accuracy_score(y_te_cls, y_pred_cls)
    cls_report = classification_report(
        y_te_cls, y_pred_cls,
        target_names=["Low Acceptance (0)", "High Acceptance (1)"],
        output_dict=True
    )
    cm = confusion_matrix(y_te_cls, y_pred_cls)

    return {
        "lr_pipe": lr_pipe,
        "rf_reg_pipe": rf_reg_pipe,
        "reg_metrics": pd.DataFrame(reg_metrics),
        "importances": importances,
        "cls_acc": cls_acc,
        "cls_report": pd.DataFrame(cls_report).T.round(4),
        "cm": cm,
        "X_reg_cols": X_reg.columns.tolist()
    }

artifacts = train_models(df)

# --- NAVIGASI TAB ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Data Understanding (EDA)",
    "📈 2. Model Regresi (LTV)",
    "🎯 3. Klasifikasi & Confusion Matrix",
    "🔮 4. Simulasi Prediksi Pelanggan"
])

# === TAB 1: DATA UNDERSTANDING ===
with tab1:
    st.subheader("Ringkasan Dataset Dompet Digital")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Jumlah Pelanggan", f"{df.shape[0]:,}")
    col2.metric("Jumlah Fitur", f"{df.shape[1]}")
    col3.metric("Rata-rata LTV", f"{df['LTV'].mean():,.2f}")
    col4.metric("Missing Values", f"{df.isnull().sum().sum()}")

    with st.expander("Lihat Sampel Data & Statistik Deskriptif", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown("**Statistik Deskriptif Fitur Numerik:**")
        st.dataframe(df.describe().T.round(2), use_container_width=True)

    st.subheader("Visualisasi Eksplorasi Data (EDA)")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    sns.histplot(df["LTV"], bins=40, kde=True, color="#2b5c8f", ax=axes[0, 0])
    axes[0, 0].set_title(f"Distribusi LTV (Skewness: {df['LTV'].skew():.4f})")

    sns.scatterplot(
        data=df.sample(min(1000, len(df)), random_state=42),
        x="Total_Spent", y="LTV", hue="Income_Level", alpha=0.7, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Hubungan Total Spent vs LTV (Sampel 1.000 Data)")

    sns.boxplot(
        data=df, x="Income_Level", y="LTV", hue="Income_Level",
        order=["Low", "Middle", "High"], palette="Blues", legend=False, ax=axes[1, 0]
    )
    axes[1, 0].set_title("Sebaran LTV Berdasarkan Tingkat Pendapatan")

    sns.countplot(
        data=df, x="App_Usage_Frequency", hue="App_Usage_Frequency",
        order=["Monthly", "Weekly", "Daily"], palette="Greens", legend=False, ax=axes[1, 1]
    )
    axes[1, 1].set_title("Distribusi Frekuensi Penggunaan Aplikasi")

    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Matriks Korelasi Fitur Numerik")
    fig_corr, ax_corr = plt.subplots(figsize=(11, 7))
    corr_matrix = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax_corr)
    st.pyplot(fig_corr)

# === TAB 2: EVALUASI REGRESI ===
with tab2:
    st.subheader("Perbandingan Performa Model Regresi (Target: LTV)")
    st.dataframe(artifacts["reg_metrics"], use_container_width=True)

    st.subheader("Top 5 Fitur Paling Berpengaruh terhadap LTV (Random Forest)")
    top5 = artifacts["importances"].head(5)
    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.dataframe(top5.rename("Importance Score").round(4), use_container_width=True)
    with col_b:
        fig_imp, ax_imp = plt.subplots(figsize=(7, 3.5))
        top5.sort_values().plot(kind="barh", color="#2b5c8f", ax=ax_imp)
        ax_imp.set_title("Top 5 Feature Importance")
        st.pyplot(fig_imp)

# === TAB 3: KLASIFIKASI & CONFUSION MATRIX ===
with tab3:
    st.subheader("Evaluasi Random Forest Classifier (Target: High Acceptance / Daily Usage)")
    st.metric("Akurasi Model Klasifikasi", f"{artifacts['cls_acc']*100:.2f}%")

    col_c1, col_c2 = st.columns([1.2, 1])
    with col_c1:
        st.markdown("**Classification Report:**")
        st.dataframe(artifacts["cls_report"], use_container_width=True)

    with col_c2:
        st.markdown("**Confusion Matrix:**")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=artifacts["cm"],
            display_labels=["Low Acceptance", "High Acceptance"]
        )
        disp.plot(cmap="Blues", ax=ax_cm, values_format="d")
        ax_cm.set_title("Confusion Matrix")
        ax_cm.grid(False)
        st.pyplot(fig_cm)

# === TAB 4: SIMULASI PREDIKSI PELANGGAN BARU ===
with tab4:
    st.subheader("Simulasi Prediksi Nilai LTV Pelanggan")
    with st.form("form_prediksi"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (Usia)", min_value=16, max_value=80, value=35)
            location = st.selectbox("Location", ["Urban", "Suburban", "Rural"])
            income = st.selectbox("Income_Level", ["Low", "Middle", "High"])
            app_freq = st.selectbox("App_Usage_Frequency", ["Daily", "Weekly", "Monthly"])
            pay_method = st.selectbox("Preferred_Payment_Method", ["UPI", "Debit Card", "Credit Card", "Wallet Balance"])
            satisfaction = st.slider("Customer_Satisfaction_Score", 1, 10, 7)

        with c2:
            total_tx = st.number_input("Total_Transactions", min_value=1, max_value=2000, value=450)
            avg_tx = st.number_input("Avg_Transaction_Value", min_value=1.0, value=10000.0)
            max_tx = st.number_input("Max_Transaction_Value", min_value=1.0, value=30000.0)
            min_tx = st.number_input("Min_Transaction_Value", min_value=1.0, value=2500.0)
            total_spent = st.number_input("Total_Spent", min_value=100.0, value=4500000.0)
            active_days = st.number_input("Active_Days", min_value=1, max_value=365, value=180)

        with c3:
            last_tx_days = st.number_input("Last_Transaction_Days_Ago", min_value=0, max_value=365, value=30)
            loyalty_pts = st.number_input("Loyalty_Points_Earned", min_value=0, value=2500)
            referral_cnt = st.number_input("Referral_Count", min_value=0, value=15)
            cashback = st.number_input("Cashback_Received", min_value=0.0, value=2500.0)
            tickets = st.number_input("Support_Tickets_Raised", min_value=0, value=5)
            res_time = st.number_input("Issue_Resolution_Time (jam)", min_value=0.0, value=24.0)

        submitted = st.form_submit_button("Prediksi LTV Sekarang")

    if submitted:
        input_df = pd.DataFrame([{
            "Age": age,
            "Location": location,
            "Income_Level": income,
            "Total_Transactions": total_tx,
            "Avg_Transaction_Value": avg_tx,
            "Max_Transaction_Value": max_tx,
            "Min_Transaction_Value": min_tx,
            "Total_Spent": total_spent,
            "Active_Days": active_days,
            "Last_Transaction_Days_Ago": last_tx_days,
            "Loyalty_Points_Earned": loyalty_pts,
            "Referral_Count": referral_cnt,
            "Cashback_Received": cashback,
            "App_Usage_Frequency": app_freq,
            "Preferred_Payment_Method": pay_method,
            "Support_Tickets_Raised": tickets,
            "Issue_Resolution_Time": res_time,
            "Customer_Satisfaction_Score": satisfaction
        }])

        pred_lr = artifacts["lr_pipe"].predict(input_df)[0]
        pred_rf = artifacts["rf_reg_pipe"].predict(input_df)[0]

        res1, res2 = st.columns(2)
        res1.success(f"**Prediksi LTV (Linear Regression):** {pred_lr:,.2f}")
        res2.info(f"**Prediksi LTV (Random Forest Regressor):** {pred_rf:,.2f}")
