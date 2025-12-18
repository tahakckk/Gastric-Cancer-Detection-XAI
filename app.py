import streamlit as st
import torch
import joblib
import pandas as pd
import numpy as np
from PIL import Image
from catboost import CatBoostClassifier, Pool
from transformers import ViTForImageClassification, ViTImageProcessor

st.set_page_config(page_title="GastricAI Diagnostic", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; font-weight: bold; }
    /* color ekleyerek metni görünür kılıyoruz */
    .report-box { 
        padding: 20px; 
        border-radius: 10px; 
        background-color: white; 
        border-left: 5px solid #007bff; 
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        color: #31333F; 
    }
    .risk-high { color: #d9534f; font-weight: bold; }
    .risk-low { color: #5cb85c; font-weight: bold; }
    /* Başlıkların rengini sabitlemek için */
    .report-box h4 { color: #1f1f1f; margin-top: 0; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    try:
        meta = joblib.load('model_metadata.joblib')
        model_name = "google/vit-base-patch16-224-in21k"
        processor = ViTImageProcessor.from_pretrained(model_name)
        vit_model = ViTForImageClassification.from_pretrained(model_name, num_labels=len(meta['classes']))
        vit_model.load_state_dict(torch.load('vit_gastric_model.pth', map_location='cpu'))
        vit_model.eval()
        cb_model = CatBoostClassifier()
        cb_model.load_model('catboost_clinical_model.cbm')
        return vit_model, processor, cb_model, meta
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None, None, None

vit_model, processor, cb_model, meta = load_assets()

if vit_model is None:
    st.stop()

st.title("🩺 Gastric Cancer Multi-Modal Diagnostic System")
st.markdown("##### Decision Support System: Vision Transformer & CatBoost Analytics")
st.markdown("---")

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.header("Pathology Image Analysis")
    uploaded_file = st.file_uploader("Upload H&E Tissue Slide", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Tissue Specimen", use_container_width=True)
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = vit_model(**inputs).logits
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, pred_idx = torch.max(probs, 1)
        detected_class = meta['classes'][pred_idx.item()]
        st.info(f"**Pathological Findings:** {detected_class} ({conf.item()*100:.2f}% Confidence)")

with col2:
    st.header("Clinical Patient Profile")
    with st.form("clinical_form"):
        age = st.slider("Patient Age", 18, 100, 55)
        sex = st.selectbox("Sex", ["Male", "Female"])
        histology = st.selectbox("Histological Type", ["Tubular adenocarcinoma", "Mucinous adenocarcinoma", "Other"])
        
        # Seçenekler ve Değer Tiplemesi
        lauren_val = st.selectbox("Lauren Classification", options=[0.0, 1.0, 2.0], format_func=lambda x: ["Intestinal", "Mixed", "Diffuse"][int(x)])
        lvi_val = st.radio("Lymphovascular Invasion (LVI)", options=[0.0, 1.0], format_func=lambda x: "Negative" if x == 0 else "Positive")
        stroma_val = st.selectbox("Stroma Quantity", options=[0.0, 1.0, 2.0], format_func=lambda x: ["Medullary", "Intermediate", "Scirrhous"][int(x)])
        
        # Infil_Pattern modelde Kategorik (Metin) olarak eğitilmiş
        infil_val = st.selectbox("Infiltration Pattern", options=["INFa", "INFb", "INFc"])
        her2_val = st.selectbox("HER-2 Status", options=[0.0, 1.0, 2.0, 3.0], format_func=lambda x: ["Negative", "1+", "2+", "3+"][int(x)])
        
        submit = st.form_submit_button("Generate Integrated Diagnostic Report")

if submit:
    st.markdown("---")
    st.header("Integrated Diagnostic Report")
    
    # MODELİN ŞEMASINA GÖRE TAM SENKRONİZASYON
    input_df = pd.DataFrame([[
        str(sex),             # 0: Sex (Cat)
        float(age),           # 1: Age (Num)
        str(histology),       # 2: Histology (Cat)
        float(lauren_val),    # 3: Lauren_Class (Num)
        float(lvi_val),       # 4: LVI (Num)
        float(0.0),           # 5: Venous_Inv (Num)
        float(0.0),           # 6: Perineural_Inv (Num)
        float(stroma_val),    # 7: Stroma_Qty (Num)
        str(infil_val),       # 8: Infil_Pattern (Cat) -> HATAYI ÇÖZEN DEĞİŞİKLİK
        float(her2_val)       # 9: HER-2 (Num)
    ]], columns=['Sex', 'Age', 'Histology', 'Lauren_Class', 'LVI', 'Venous_Inv', 
                  'Perineural_Inv', 'Stroma_Qty', 'Infil_Pattern', 
                  'HER-2(Negative=0，1=1+，2=2+，3=3+)'])
    
    # Modelin "Kategorik" dediği sütunları listeliyoruz
    cat_cols = ['Sex', 'Histology', 'Infil_Pattern']
    
    # Modelin "Sayısal (Float)" dediği sütunlar
    num_cols = ['Age', 'Lauren_Class', 'LVI', 'Venous_Inv', 'Perineural_Inv', 'Stroma_Qty', 'HER-2(Negative=0，1=1+，2=2+，3=3+)']
    
    for col in cat_cols:
        input_df[col] = input_df[col].astype(str)
    for col in num_cols:
        input_df[col] = pd.to_numeric(input_df[col]).astype(float)
    
    pool_data = Pool(data=input_df, cat_features=cat_cols)
    
    try:
        risk_prob = cb_model.predict_proba(pool_data)[0][1]
        risk_label = "HIGH RISK (Stage III-IV)" if risk_prob > 0.5 else "LOW/MODERATE RISK (Stage I-II)"
        
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown(f"""<div class="report-box"><h4>Pathological Identification</h4><p>Category: <b>{detected_class if uploaded_file else "N/A"}</b></p></div>""", unsafe_allow_html=True)
        with r_col2:
            risk_class = "risk-high" if risk_prob > 0.5 else "risk-low"
            st.markdown(f"""<div class="report-box"><h4>Clinical Risk Assessment</h4><p>Status: <span class="{risk_class}">{risk_label}</span></p><p>Score: <b>{risk_prob*100:.1f}%</b></p></div>""", unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Inference Error: {e}")

    # st.warning("**Disclaimer:** For clinical decision support only.")