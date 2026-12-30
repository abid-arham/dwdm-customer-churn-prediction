import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))

md("""# Customer Churn Prediction — DWDM Mini Project

**Dataset:** IBM Telco Customer Churn (public; mirrored on Kaggle and IBM's own GitHub)
**Task:** Binary classification — will a customer churn?
**Models compared:** Decision Tree, K-Nearest Neighbours, Gaussian Naive Bayes

Run with Kernel → Restart & Run All. Figures are also saved to `../report/figures/` for use in the PDF report.""")

code("""import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, ConfusionMatrixDisplay,
                              roc_curve, auc)

RANDOM_STATE = 42
sns.set_style("whitegrid")
FIG_DIR = "../report/figures"
os.makedirs(FIG_DIR, exist_ok=True)
%matplotlib inline""")

md("## 1. Load Data")
code("""df = pd.read_csv("../data/Telco-Customer-Churn.csv")
print(df.shape)
df.head()""")

md("""## 2. Analysis
Attribute types, missing values, duplicates, and class balance, with a comment under each chart.""")

code("""df.info()""")

code("""print("Duplicate rows:", df.duplicated().sum())
print("Blank TotalCharges entries:", (df['TotalCharges'].str.strip() == "").sum())
print("Null counts (pandas-detected):\\n", df.isnull().sum()[df.isnull().sum() > 0])""")

code("""fig, ax = plt.subplots(figsize=(5,4))
df['Churn'].value_counts(normalize=True).plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452'])
ax.set_title("Class balance: Churn")
ax.set_ylabel("Proportion")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/class_balance.png", dpi=150)
plt.show()
print(df['Churn'].value_counts(normalize=True).round(3))""")

md("**Comment:** About 26.5% of customers churned — the classes are imbalanced, so accuracy alone will be misleading; precision/recall/F1 matter more (handled in Evaluation).")

code("""fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(data=df, x='Contract', hue='Churn', ax=ax)
ax.set_title("Churn by contract type")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/churn_by_contract.png", dpi=150)
plt.show()""")

md("**Comment:** Month-to-month contracts churn far more than one- or two-year contracts — contract length looks like a strong predictor.")

code("""fig, ax = plt.subplots(figsize=(6,4))
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, kde=True, ax=ax)
ax.set_title("Tenure distribution by churn")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/tenure_by_churn.png", dpi=150)
plt.show()""")

md("**Comment:** Churners are concentrated in the first few months of tenure; long-tenure customers rarely churn.")

code("""numeric_preview = df[['tenure','MonthlyCharges']].copy()
numeric_preview['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
fig, ax = plt.subplots(figsize=(4,3.2))
sns.heatmap(numeric_preview.corr(), annot=True, cmap='coolwarm', ax=ax)
ax.set_title("Correlation: numeric features")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=150)
plt.show()""")

md("**Comment:** `TotalCharges` is strongly correlated with `tenure` (longer customers accumulate more charges), so it carries limited extra information beyond tenure x MonthlyCharges.")

md("## 3. Preprocessing\nEach step is applied only because it's needed, with a stated reason.")

code("""df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print("Rows with missing TotalCharges after coercion:", df['TotalCharges'].isna().sum())
print("Their tenure values:", sorted(df.loc[df['TotalCharges'].isna(), 'tenure'].unique()))
df['TotalCharges'] = df['TotalCharges'].fillna(0)""")

md("**Reason:** The 11 blank `TotalCharges` values all belong to customers with `tenure == 0` (brand-new customers not yet billed) — filled with 0 because that is the factually correct value, not a guess.")

code("""df = df.drop(columns=['customerID'])""")

md("**Reason:** `customerID` is a unique identifier with no predictive value; keeping it would only add noise and overfitting risk.")

code("""binary_cols = ['Partner','Dependents','PhoneService','PaperlessBilling','Churn']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})""")

md("**Reason:** `gender` and the Yes/No columns are true binary categories, mapped to 0/1 directly instead of one-hot encoding, which would add redundant columns.")

code("""multi_cat_cols = ['MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
                   'DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
                   'Contract','PaymentMethod']
df = pd.get_dummies(df, columns=multi_cat_cols, drop_first=True)
print("Shape after encoding:", df.shape)""")

md("**Reason:** These columns have 3+ categories with no natural order (including variants like 'No internet service') — one-hot encoding avoids inventing a false ranking between them. `drop_first=True` removes redundant, collinear columns.")

code("""print("Duplicate rows after cleaning:", df.duplicated().sum())
print("Remaining nulls:", df.isnull().sum().sum())""")

md("**Check:** No duplicate rows and no remaining nulls — confirms the dataset is clean after the steps above.")

code("""X = df.drop(columns=['Churn'])
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

print("Train:", X_train.shape, " Test:", X_test.shape)""")

md("""**Reason:** The split is stratified on `Churn` to preserve the ~73/27 class ratio in both sets. The scaler is fit only on the training data, then applied to the test data, to avoid data leakage. A scaled copy is kept separately because KNN is distance-based and needs it; the Decision Tree and Naive Bayes use the unscaled version since tree splits and Gaussian likelihoods are unaffected by linear scaling.""")

md("""## 4. Algorithm Selection & Application
Decision Tree, KNN, and Naive Bayes are compared because this is a binary classification problem with a mix of categorical and numeric features — a rule-based model, a distance-based model, and a probabilistic model represent three different inductive biases, and comparing them shows which fits this data best.""")

code("""f1_scores = []
k_values = list(range(1, 31, 2))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=cv, scoring='f1')
    f1_scores.append(scores.mean())

best_k = k_values[int(np.argmax(f1_scores))]
plt.figure(figsize=(6,4))
plt.plot(k_values, f1_scores, marker='o')
plt.axvline(best_k, color='red', linestyle='--', label=f'best k={best_k}')
plt.xlabel("k"); plt.ylabel("CV F1 score"); plt.title("KNN: choosing k")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/knn_k_selection.png", dpi=150)
plt.show()
print("Best k:", best_k)""")

md("**Parameter justification:** `k` is chosen by 5-fold cross-validated F1 (not accuracy, because of the class imbalance), sweeping odd values 1-29 to avoid ties.")

code("""param_grid = {'max_depth': [3, 5, 7, 10, None], 'min_samples_leaf': [1, 5, 10]}
dt_grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE), param_grid, cv=cv, scoring='f1')
dt_grid.fit(X_train, y_train)
print("Best params:", dt_grid.best_params_)
print("Best CV F1:", round(dt_grid.best_score_, 3))""")

md("**Parameter justification:** `max_depth` and `min_samples_leaf` are grid-searched with the same 5-fold CV / F1 criterion, to limit overfitting — an unconstrained tree would simply memorise the training set.")

code("""best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(X_train_scaled, y_train)

best_dt = dt_grid.best_estimator_  # already refit on the full training set by GridSearchCV

nb = GaussianNB()
nb.fit(X_train, y_train)

models = {
    "Decision Tree": (best_dt, X_test),
    "KNN": (best_knn, X_test_scaled),
    "Naive Bayes": (nb, X_test),
}""")

md("**Naive Bayes** needs no tuning here — it is included as a fast probabilistic baseline. Its independence assumption is unrealistic for correlated billing features, a limitation revisited in Findings.")

md("""## 5. Evaluation
Stratified 5-fold CV was used during tuning above. Held-out test-set metrics below: confusion matrix, accuracy, precision, recall, F1, and ROC/AUC — chosen because, with an imbalanced target, a single accuracy number would hide how many actual churners each model misses.""")

code("""results = []
fig_cm, axes = plt.subplots(1, 3, figsize=(15,4))
fig_roc, ax_roc = plt.subplots(figsize=(5.5,4.5))

for i, (name, (model, X_te)) in enumerate(models.items()):
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                     "Recall": rec, "F1": f1, "AUC": roc_auc})

    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"]).plot(ax=axes[i], colorbar=False)
    axes[i].set_title(name)

    ax_roc.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

fig_cm.tight_layout()
fig_cm.savefig(f"{FIG_DIR}/confusion_matrices.png", dpi=150)

ax_roc.plot([0, 1], [0, 1], 'k--', label="Random")
ax_roc.set_xlabel("False Positive Rate"); ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC curves"); ax_roc.legend()
fig_roc.tight_layout()
fig_roc.savefig(f"{FIG_DIR}/roc_curves.png", dpi=150)
plt.show()

results_df = pd.DataFrame(results).set_index("Model").round(3)
results_df.to_csv(f"{FIG_DIR}/../results_table.csv")
results_df""")

code("""importances = pd.Series(best_dt.feature_importances_, index=X_train.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(6,4))
importances.plot(kind='barh')
plt.gca().invert_yaxis()
plt.title("Decision Tree: top 10 feature importances")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150)
plt.show()""")

md("## 6. Results and Findings")

md("""_This cell is filled in after the run above with the actual numbers — see the Results and Findings section of the PDF report for the final write-up (data: `report/results_table.csv`, figures: `report/figures/`)._""")

nb['cells'] = cells
nbf.write(nb, "/home/arham/Downloads/DWDM/notebooks/churn_analysis.ipynb")
print("notebook written")
