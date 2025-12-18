!pip install transformers datasets torch torchvision scikit-learn


import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shutil
import joblib

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize
from itertools import cycle
from catboost import CatBoostClassifier

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings("ignore")


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n>>> System Check: \n Device in use: {device}")


image_data_dir = '/kaggle/input/gastric-cancer-data/HMU-GC-HE-30K/all_image'
clinical_file_path = "/kaggle/input/gastric-cancer-data/HMU-GC-Clinical.csv"

classes = sorted(os.listdir(image_data_dir))
print(f"\n>>> Dataset Loaded. \n Detected Image Classes: {classes}")


print("\n>>>Exploratory Data Analysis")

# A. Class Distribution Analysis
class_counts = {cls: len(os.listdir(os.path.join(image_data_dir, cls))) for cls in classes}
plt.figure(figsize=(10, 5))
sns.barplot(x=list(class_counts.keys()), y=list(class_counts.values()), hue=list(class_counts.keys()), palette='viridis', legend=False)
plt.title('Image Distribution per Tissue Class')
plt.ylabel('Count')
plt.show()

# B. Sample Visualizations
plt.figure(figsize=(10, 6))
for i, cls in enumerate(classes):
    img_name = os.listdir(os.path.join(image_data_dir, cls))[0]
    img_path = os.path.join(image_data_dir, cls, img_name)
    img = plt.imread(img_path)
    plt.subplot(1, len(classes), i+1)
    plt.imshow(img)
    plt.title(f"Type: {cls}")
    plt.axis('off')
plt.suptitle('Sample Histopathology Slides (Raw Data)', fontsize=16)
plt.show()


print("\n>>> Model Training...")

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
EPOCHS = 5
LABEL_SMOOTHING = 0.1

processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')

# Data Augmentation
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
])

# Loading and Splitting
full_img_dataset = datasets.ImageFolder(root=image_data_dir)
train_idx, test_idx = train_test_split(list(range(len(full_img_dataset))), test_size=0.2, stratify=full_img_dataset.targets)

train_dataset = torch.utils.data.Subset(datasets.ImageFolder(root=image_data_dir, transform=train_transform), train_idx)
test_dataset = torch.utils.data.Subset(datasets.ImageFolder(root=image_data_dir, transform=test_transform), test_idx)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)



# Initialize Model
model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224-in21k',
    num_labels=len(classes),
    id2label={str(i): c for i, c in enumerate(classes)},
    label2id={c: str(i) for i, c in enumerate(classes)}
)
model.to(device)

# Optimizer, Scheduler, and Criterion
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

print(f"\n>>> Training Loop (Epochs: {EPOCHS})...")
for epoch in range(EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{EPOCHS}")
    
    for step, (images, labels) in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images).logits
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        # Yükleme barının yanına anlık loss değerini yazdırıyoruz
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100*correct/total:.2f}%"})
    
    scheduler.step()
    print(f"\n--> Epoch {epoch+1} Completed. Avg Loss: {total_loss/len(train_loader):.4f}")


    ADDITIONAL_EPOCHS = 10
START_EPOCH = 5 
TOTAL_EPOCHS = START_EPOCH + ADDITIONAL_EPOCHS
PATIENCE = 3 
best_val_acc = 82.16
stagnant_epochs = 0

print(f"\n>>> Resuming Training from Epoch {START_EPOCH + 1}...")
print(f">>> Target Total Epochs: {TOTAL_EPOCHS} | Device: {device}")

for epoch in range(START_EPOCH, TOTAL_EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{TOTAL_EPOCHS}")
    
    for step, (images, labels) in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images).logits
        loss = criterion(outputs, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        progress_bar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100*correct/total:.2f}%"})

    # VALIDATION STEP 
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images).logits
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
    
    current_val_acc = 100 * val_correct / val_total
    scheduler.step()
    
    print(f"\n--> Epoch {epoch+1} Results: Train Acc: {100*correct/total:.2f}% | Val Acc: {current_val_acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.8f}")

    # Early Stopping & Checkpoint
    if current_val_acc > best_val_acc:
        best_val_acc = current_val_acc
        stagnant_epochs = 0
        torch.save(model.state_dict(), 'best_vit_model_resumed.pth')
        print(f"*** New Record! Accuracy: {best_val_acc:.2f}% - Model Saved. ***")
    else:
        stagnant_epochs += 1
        print(f"--- No improvement for {stagnant_epochs} epoch(s). ---")
    
    if stagnant_epochs >= PATIENCE:
        print(f"\n>>> EARLY STOPPING TRIGGERED at Epoch {epoch+1}")
        break

# Best Model Loaded
if os.path.exists('best_vit_model_resumed.pth'):
    model.load_state_dict(torch.load('best_vit_model_resumed.pth'))
    print("\n>>> Best resumed weights loaded for final analysis.")


    model.eval()
y_true = []
y_pred = []

print("\n>>> Evaluating best model on test set...")
with torch.no_grad():
    for images, labels in tqdm(test_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images).logits
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

print("\n--- IMAGE CLASSIFICATION REPORT ---")
print(classification_report(y_true, y_pred, target_names=classes))

# Karışıklık Matrisi Görselleştirme
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('ViT Model: Which tissues are getting confused?')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


model.eval()
y_true = []
y_probs = []
y_pred = []

with torch.no_grad():
    for images, labels in tqdm(test_loader):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images).logits
        
        # Softmax Posibbility
        probs = torch.nn.functional.softmax(outputs, dim=1)
        
        y_true.extend(labels.cpu().numpy())
        y_probs.extend(probs.cpu().numpy())
        y_pred.extend(torch.argmax(probs, dim=1).cpu().numpy())

test_acc = accuracy_score(y_true, y_pred)
print(f"\n[SUMMARY] Final Test Accuracy: %{test_acc*100:.2f}")

# ROC-AUC
y_true_bin = label_binarize(y_true, classes=range(len(classes)))
n_classes = len(classes)

fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], np.array(y_probs)[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])


plt.figure(figsize=(12, 8))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple', 'yellow', 'brown'])

for i, color in zip(range(n_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'ROC curve of {classes[i]} (area = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Specificty)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.title('Multi-class ROC-AUC: ViT Diagnostics Performance')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()


print(">>> Clinical Data Analysis")

df_clinical = pd.read_csv(clinical_file_path)

rename_dict = {
    'Histological Type': 'Histology',
    'Lauren classification(Intestinal=0, Mixed=1, Diffuse=2)': 'Lauren_Class',
    'Lymphovascular Invasion(Negative=0，Positive=1)': 'LVI',
    'Venous Invasion(Negative=0，Positive=1)': 'Venous_Inv',
    'Perineural Invasion(Negative=0，Positive=1)': 'Perineural_Inv',
    'Stroma Quantity(Medullary=0，Intermediate=1，Scirrhous=2)': 'Stroma_Qty',
    'Tumor Infiltration Pattern': 'Infil_Pattern',
    'HER-2(Negative=0，1=1+., 2=2+., 3=3+)': 'HER2'
}
df_clinical.rename(columns=rename_dict, inplace=True)
df_clinical.columns = [c.strip().replace(' ', '_') for c in df_clinical.columns]

missing_counts = df_clinical.isnull().sum()
print(f"Missing Values Detected:\n{missing_counts[missing_counts > 0]}")

categorical_cols = df_clinical.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical Columns for Encoding:\n{categorical_cols}")


plt.figure(figsize=(10, 4))
sns.heatmap(df_clinical.isnull(), cbar=False, cmap='viridis')
plt.title('Clinical Data Quality Map (Yellow = Missing Data)')
plt.show()

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
sns.histplot(df_clinical['Age'], kde=True, color='teal', bins=20)
plt.title('Patient Age Distribution')

plt.subplot(1, 2, 2)
sns.countplot(x='Sex', data=df_clinical, hue='Sex', palette='pastel', legend=False)
plt.title('Gender Distribution')
plt.show()

df_encoded = df_clinical.copy()
le = LabelEncoder()
for col in df_encoded.columns:
    if df_encoded[col].dtype == 'object':
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))


plt.figure(figsize=(12, 10))
drop_cols = ['Patient', 'Unnamed:_15', 'Unnamed:_16']
corr_matrix = df_encoded.drop(columns=[c for c in drop_cols if c in df_encoded.columns]).corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Clinical Feature Correlation Heatmap')
plt.show()


print("\n>>> Preparing Data for Risk Prediction...")

# 1. Target Mapping (High Risk: Stage III & IV)
def map_risk_level(stage):
    if pd.isna(stage): return None
    s = str(stage)
    # Detection for both standard (III) and special unicode (Ⅲ) characters
    if any(x in s for x in ['Ⅲ', 'Ⅳ', 'III', 'IV']):
        return 1 # High Risk
    return 0 # Low/Moderate Risk

df_clinical['Target_Risk'] = df_clinical['Comprehensive_Staging'].apply(map_risk_level)
df_final = df_clinical.dropna(subset=['Target_Risk']).copy()

# We exclude identifiers and T,N,M components as they directly compose the target stage
X = df_final.drop(columns=['Patient', 'Target_Risk', 'Comprehensive_Staging', 
                           'T_staging', 'N_staging', 'M_staging', 
                           'Unnamed:_15', 'Unnamed:_16'], errors='ignore')
y = df_final['Target_Risk'].astype(int)

# 3. Handling NaNs for Categorical Features
cat_features = [col for col in X.columns if X[col].dtype == 'object' or col in categorical_cols]
for col in cat_features:
    X[col] = X[col].fillna("Missing").astype(str)

cat_features_indices = [X.columns.get_loc(col) for col in cat_features]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f">>> Training CatBoost with {len(X_train)} samples...")
cat_model = CatBoostClassifier(
    iterations=800,
    learning_rate=0.02,
    depth=5,
    l2_leaf_reg=10,
    verbose=0
)

cat_model.fit(X_train, y_train, cat_features=cat_features_indices)
print(">>> Clinical Model Training Complete.")


print("\n--- CLINICAL RISK CLASSIFICATION REPORT ---")
y_pred_cat = cat_model.predict(X_test)
print(classification_report(y_test, y_pred_cat))

# Visualizing Feature Importance
plt.figure(figsize=(10, 6))
importance = cat_model.get_feature_importance()
feature_names = X.columns
sorted_idx = np.argsort(importance)

plt.barh(feature_names[sorted_idx], importance[sorted_idx], color='teal')
plt.title('Clinical Feature Importance: What drives the cancer risk?')
plt.xlabel('Importance Score')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.show()


cat_model.save_model('catboost_clinical_model.cbm')
torch.save(model.state_dict(), 'vit_gastric_model.pth')

metadata = {
    'classes': classes,
    'cat_features': categorical_cols,
    'risk_mapping': {1: 'High Risk (Stage III-IV)', 0: 'Low/Moderate Risk (Stage I-II)'}
}

joblib.dump(metadata, 'model_metadata.joblib')

print("Model and Metadata Saved")      