import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    accuracy_score,
    roc_curve,
    auc
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam

# Load dataset
df = pd.read_csv(r"E:\College\breast-cancer.csv")
df.drop(columns=['id'], inplace=True)
df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})

# Define features and target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Visualization
plt.figure(figsize=(6, 4))
sns.countplot(x='diagnosis', data=df, palette='Set2')
plt.xticks([0, 1], ['Benign', 'Malignant'])
plt.title('Diagnosis Class Distribution')
plt.xlabel('Diagnosis')
plt.ylabel('Count')
plt.show()

# Top correlated features
corr = df.corr()
top_corr = corr['diagnosis'].abs().sort_values(ascending=False)[1:11]
plt.figure(figsize=(8, 5))
sns.barplot(x=top_corr.values, y=top_corr.index, palette='viridis')
plt.title("Top 10 Features Most Correlated with Diagnosis")
plt.xlabel("Correlation with Diagnosis")
plt.show()

# Hyperparameter tuning
param_grid_rbf = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.001, 0.01, 0.1], 'kernel': ['rbf']}
param_grid_linear = {'C': [0.1, 1, 10], 'kernel': ['linear']}
param_grid_poly = {'C': [0.1, 1, 10], 'gamma': ['scale', 0.01, 0.1], 'degree': [2, 3, 4], 'kernel': ['poly']}

print("Performing Grid Search for each SVM model...\n")

grids = {}
for name, param_grid in zip(
    ['SVC (RBF)', 'Linear SVM', 'Polynomial SVM'],
    [param_grid_rbf, param_grid_linear, param_grid_poly]
):
    grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train_scaled, y_train)
    grids[name] = grid
    print(f"{name} Best Params: {grid.best_params_}")
    print(f"{name} Best Accuracy (CV): {grid.best_score_:.4f}\n")

# Evaluate best SVM models
print("\nTuned SVM Model Evaluation:\n")
results = []
for name, grid in grids.items():
    model = grid.best_estimator_
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    results.append({
        "Model": name + " (Tuned)",
        "Accuracy": acc,
        "Precision": report['1']['precision'],
        "Recall": report['1']['recall'],
        "F1-score": report['1']['f1-score']
    })
    print(f"{name} Test Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Malignant'])
    disp.plot(cmap='Blues')
    plt.title(f'{name} - Confusion Matrix (Tuned)')
    plt.show()

# Neural Network
def build_model(activation='relu'):
    model = Sequential()
    model.add(Input(shape=(X_train_scaled.shape[1],)))
    model.add(Dense(16, activation=activation))
    model.add(Dense(8, activation=activation))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

model_relu = build_model('relu')
history_relu = model_relu.fit(
    X_train_scaled, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test_scaled, y_test),
    verbose=0
)

loss, accuracy = model_relu.evaluate(X_test_scaled, y_test, verbose=0)
y_pred_nn = (model_relu.predict(X_test_scaled) > 0.5).astype("int32")
report_nn = classification_report(y_test, y_pred_nn, output_dict=True)

# Append NN results
results.append({
    "Model": "Neural Network (ReLU)",
    "Accuracy": accuracy,
    "Precision": report_nn['1']['precision'],
    "Recall": report_nn['1']['recall'],
    "F1-score": report_nn['1']['f1-score']
})

print(f"\nNeural Network (ReLU) Accuracy: {accuracy:.4f}")
print("Classification Report (ReLU):")
print(classification_report(y_test, y_pred_nn))

cm_nn = confusion_matrix(y_test, y_pred_nn)
disp_nn = ConfusionMatrixDisplay(confusion_matrix=cm_nn, display_labels=['Benign', 'Malignant'])
disp_nn.plot(cmap='Purples')
plt.title('Neural Network (ReLU) - Confusion Matrix')
plt.show()

# Plot NN loss curve
plt.plot(history_relu.history['loss'], label='Train Loss')
plt.plot(history_relu.history['val_loss'], label='Validation Loss')
plt.title('Loss Curve (ReLU)')
plt.xlabel('Epoch')
plt.ylabel('Binary Crossentropy Loss')
plt.legend()
plt.grid(True)
plt.show()

# Compare models
comparison_df = pd.DataFrame(results)
print("\nModel Performance Comparison:")
print(comparison_df)

# ROC Curve
plt.figure(figsize=(8, 6))
for name, grid in grids.items():
    model = grid.best_estimator_
    y_proba = model.decision_function(X_test_scaled)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

y_proba_nn = model_relu.predict(X_test_scaled).ravel()
fpr_nn, tpr_nn, _ = roc_curve(y_test, y_proba_nn)
roc_auc_nn = auc(fpr_nn, tpr_nn)
plt.plot(fpr_nn, tpr_nn, label=f'Neural Network (AUC = {roc_auc_nn:.2f})', linestyle='--')

plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curves')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend()
plt.grid(True)
plt.show()

# Plot accuracy curve
plt.plot(history_relu.history['accuracy'], label='Train Accuracy')
plt.plot(history_relu.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training vs Validation Accuracy (NN)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()