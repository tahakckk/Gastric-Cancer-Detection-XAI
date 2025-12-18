# GastricAI: Using Vision Transformer and CatBoost to Diagnose Gastric Cancer

A **hybrid (multimodal)** artificial intelligence system called GastricAI was created to enhance stomach cancer diagnosis. This study offers doctors a complete decision assistance system by combining machine learning evaluation of clinical patient data with deep learning analysis of histopathology images.

## Key Features

- Using the Vision Transformer architecture, eight distinct tissue types (TUM, NOR, LYM, ADI, etc.) are automatically classified in Visual Analysis (ViT).
- Clinical Risk Prediction (CatBoost): This method uses biochemical data and patient demographics to determine high or low cancer risk staging.
- Combining clinical data-driven risk analysis with image-based diagnosis is known as multimodal integration.
- A Streamlit-based interface that displays model outputs in an intuitive way is called an "integrated interface."

## 🛠 Technologies Used

- **Deep Learning:** PyTorch, Hugging Face Transformers (ViT)
- **Machine Learning:** CatBoost, Scikit-learn
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn 
- **Model Management:** Git LFS (Large File Storage)

## 📂 Project Structure

```text
├── app.py                           # Streamlit interface code
├── Gastric-Cancer-Detection-XAI.ipynb # Training and Analysis Notebook
├── Gastric-Cancer-Detection-XAI.py    # Script version of the project
├── vit_gastric_model.pth            # Trained ViT model
├── catboost_clinical_model.cbm      # Trained CatBoost model
├── model_metadata.joblib            # Scaling and Label Data
```


## Installation and Usage

### Requirements
```bash
pip install torch transformers catboost pandas matplotlib seaborn streamlit joblib
```
### Starting the Application
```bash
streamlit run app.py
```

## Findings and Future Work 
In order to diagnose stomach cancer, this study highlights the significance of a multifaceted strategy that takes into account both clinical data and images. In later phases, the objective is to give a structure that pathologists can understand and to illustrate the model's decision-making processes through the integration of Grad-CAM heatmaps.

Dataset: [HMU-GC-HE-30K Histopathology Dataset](https://www.kaggle.com/datasets/mdabrarhossainzahin/gastric-cancer-data)
