"""
Quick script to evaluate the EfficientNet pre-trained model
Since the training script had a path error at the end
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from efficientnet_pytorch import EfficientNet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

print("Loading EfficientNet pre-trained model for evaluation...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Data transforms
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load test dataset
test_dataset = datasets.ImageFolder('dataset/processed/test', transform=data_transforms)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

print(f"Test samples: {len(test_dataset)}")

# Load model
model = EfficientNet.from_pretrained('efficientnet-b0')
num_features = model._fc.in_features
model._fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 2)
)

# Load best weights from stage 1 (89.62% accuracy)
print("Loading best model from stage 1...")
model.load_state_dict(torch.load('models/efficientnet_pretrained_stage1_best.pth'))
model = model.to(device)
model.eval()

# Evaluate
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating"):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Calculate metrics
accuracy = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

print("\n" + "="*80)
print("EFFICIENTNET PRE-TRAINED FINAL RESULTS")
print("="*80)
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print("="*80)
print(f"Old accuracy (from scratch): 83.88%")
print(f"New accuracy (pre-trained):  {accuracy*100:.2f}%")
print(f"Improvement: +{(accuracy - 0.8388)*100:.2f}%")
print("="*80)

# Save results
results = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1_score': f1
}

with open('results/efficientnet_pretrained_results.json', 'w') as f:
    json.dump(results, f, indent=4)

# Plot confusion matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
           xticklabels=['Genuine', 'Fake'],
           yticklabels=['Genuine', 'Fake'])
plt.title(f'EfficientNet-B0 (Pre-trained) Confusion Matrix\nAccuracy: {accuracy:.2%}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('results/efficientnet_pretrained_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✅ Saved confusion matrix to results/efficientnet_pretrained_confusion_matrix.png")
print("✅ Saved results to results/efficientnet_pretrained_results.json")
