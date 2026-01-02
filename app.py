import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_curve, roc_auc_score, 
                             ConfusionMatrixDisplay, RocCurveDisplay)

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Laptop Price Prediction & Analysis",
    page_icon="💻",
    layout="wide"
)

# ==========================================
# 2. FUNGSI LOAD DATA & TRAINING
# ==========================================
@st.cache_resource
def load_data_and_train_model():
    try:
        df = pd.read_csv('Laptop_price.csv')
    except FileNotFoundError:
        st.error("File 'Laptop_price.csv' tidak ditemukan!")
        return None, None, None, None, None

    # Feature Engineering (Target: 0 = Terjangkau, 1 = Premium)
    median_price = df['Price'].median()
    df['Price_Category'] = (df['Price'] > median_price).astype(int)
    
    # Pisahkan Fitur dan Target
    X = df.drop(columns=['Price', 'Price_Category'])
    y = df['Price_Category']

    # Preprocessing
    categorical_features = ['Brand']
    preprocessor = ColumnTransformer(
        transformers=[('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)],
        remainder='passthrough'
    )

    # Pipeline Model
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            use_label_encoder=False, 
            eval_metric='logloss',
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        ))
    ])

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    return model, df, X_test, y_test, preprocessor

# Load Data
model, df, X_test, y_test, preprocessor = load_data_and_train_model()

if model is None:
    st.stop()

# ==========================================
# 3. JUDUL & SIDEBAR
# ==========================================
st.title("💻 Dashboard Prediksi Harga Laptop (XGBoost)")
st.write("Aplikasi ini menggabungkan **Prediksi Mesin Learning** dan **Analisis Data** dalam satu tampilan.")

# Sidebar Input
st.sidebar.header("⚙️ Input Spesifikasi")
def user_input_features():
    brand = st.sidebar.selectbox('Brand', df['Brand'].unique())
    processor = st.sidebar.slider('Processor Speed (GHz)', float(df['Processor_Speed'].min()), float(df['Processor_Speed'].max()), float(df['Processor_Speed'].mean()))
    ram = st.sidebar.selectbox('RAM (GB)', sorted(df['RAM_Size'].unique()))
    storage = st.sidebar.selectbox('Storage (GB)', sorted(df['Storage_Capacity'].unique()))
    screen = st.sidebar.slider('Screen Size (Inch)', float(df['Screen_Size'].min()), float(df['Screen_Size'].max()), float(df['Screen_Size'].mean()))
    weight = st.sidebar.slider('Weight (kg)', float(df['Weight'].min()), float(df['Weight'].max()), float(df['Weight'].mean()))
    
    data = {'Brand': brand, 'Processor_Speed': processor, 'RAM_Size': ram, 
            'Storage_Capacity': storage, 'Screen_Size': screen, 'Weight': weight}
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# ==========================================
# 4. TABS UTAMA (PREDIKSI, EVALUASI, ANALISIS)
# ==========================================
tab1, tab2, tab3 = st.tabs(["🚀 Prediksi", "📊 Evaluasi Model", "📈 Analisis Data (EDA)"])

# --- TAB 1: PREDIKSI ---
with tab1:
    st.subheader("Coba Prediksi Data Baru")
    st.dataframe(input_df)
    
    if st.button("Hitung Prediksi"):
        prediction = model.predict(input_df)
        prob = model.predict_proba(input_df)
        
        col1, col2 = st.columns(2)
        with col1:
            if prediction[0] == 0:
                st.success("🏷️ **Kategori: TERJANGKAU**")
            else:
                st.error("💎 **Kategori: PREMIUM**")
        with col2:
            st.metric("Confidence Level", f"{prob[0][prediction[0]]*100:.2f}%")
            st.progress(int(prob[0][prediction[0]]*100))

# --- TAB 2: EVALUASI MODEL (Semua Grafik Evaluasi) ---
with tab2:
    st.header("Performa Model XGBoost")
    
    # Hitung Prediksi pada Data Test
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 1. Metrik Utama
    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Akurasi (Accuracy)", f"{acc*100:.2f}%")
    col_m2.metric("ROC AUC Score", f"{roc:.4f}")
    
    st.divider()

    col_g1, col_g2 = st.columns(2)
    
    # 2. Confusion Matrix
    with col_g1:
        st.subheader("Confusion Matrix")
        fig_cm, ax_cm = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=['Terjangkau', 'Premium'], cmap='Blues', ax=ax_cm)
        st.pyplot(fig_cm)
        
    # 3. ROC Curve
    with col_g2:
        st.subheader("ROC Curve")
        fig_roc, ax_roc = plt.subplots()
        RocCurveDisplay.from_predictions(y_test, y_prob, name="XGBoost", ax=ax_roc)
        plt.plot([0, 1], [0, 1], 'r--', label='Random Guess')
        st.pyplot(fig_roc)

    st.divider()
    
    # 4. Feature Importance (WAJIB MODUL)
    st.subheader("Feature Importance (Fitur Paling Berpengaruh)")
    # Kita perlu mengakses model asli di dalam pipeline
    xgb_model = model.named_steps['classifier']
    # Ambil nama fitur setelah one-hot encoding
    encoder = model.named_steps['preprocessor'].named_transformers_['encoder']
    cat_features = encoder.get_feature_names_out(['Brand'])
    num_features = ['Processor_Speed', 'RAM_Size', 'Storage_Capacity', 'Screen_Size', 'Weight']
    all_features = np.concatenate([cat_features, num_features])
    
    # Plot Manual agar rapi
    importance = xgb_model.feature_importances_
    fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
    sns.barplot(x=importance, y=all_features, ax=ax_imp, palette='viridis')
    ax_imp.set_title("Seberapa penting setiap spesifikasi terhadap harga?")
    st.pyplot(fig_imp)

    # 5. Classification Report
    st.subheader("Classification Report Detail")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().style.background_gradient(cmap='Greens'))

# --- TAB 3: ANALISIS DATA / EDA (Semua Grafik Data) ---
with tab3:
    st.header("Exploratory Data Analysis (EDA)")
    
    col_eda1, col_eda2 = st.columns(2)
    
    # 1. Distribusi Target
    with col_eda1:
        st.subheader("Distribusi Kategori Harga")
        fig_target, ax_target = plt.subplots()
        sns.countplot(x=df['Price_Category'], ax=ax_target, palette=['green', 'red'])
        ax_target.set_xticklabels(['Terjangkau', 'Premium'])
        st.pyplot(fig_target)
        
    # 2. Correlation Matrix
    with col_eda2:
        st.subheader("Korelasi Antar Fitur")
        fig_corr, ax_corr = plt.subplots()
        corr = df.corr(numeric_only=True)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap='coolwarm', square=True, linewidths=.5, ax=ax_corr)
        st.pyplot(fig_corr)
        
    st.divider()
    
    # 3. Analisis Brand
    st.subheader("Jumlah Laptop per Brand")
    fig_brand, ax_brand = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df, x='Brand', ax=ax_brand, palette='muted')
    st.pyplot(fig_brand)
    
    # 4. Hubungan RAM vs Kategori Harga
    st.subheader("Hubungan RAM dengan Kategori Harga")
    fig_ram, ax_ram = plt.subplots(figsize=(10, 4))
    sns.histplot(data=df, x='RAM_Size', hue='Price_Category', multiple='stack', palette=['green', 'red'])
    plt.legend(title='Kategori', labels=['Premium', 'Terjangkau'])
    st.pyplot(fig_ram)