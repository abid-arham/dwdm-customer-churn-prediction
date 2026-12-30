from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FIG = "../report/figures"

doc = Document()

# --- base style ---
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(10)
style.paragraph_format.space_after = Pt(3)
style.paragraph_format.space_before = Pt(0)

for section in doc.sections:
    section.top_margin = Inches(0.5)
    section.bottom_margin = Inches(0.5)
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)

def heading(text, size=12):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return p

def para(text, size=10, bold=False, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    return p

def bullets(items, size=9.5):
    for item in items:
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.left_indent = Inches(0.18)
        r = p.add_run(item)
        r.font.size = Pt(size)

def set_cell_text(cell, text, bold=False, size=9):
    cell.text = ""
    p = cell.paragraphs[0]
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)

def shade_cell(cell, color_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), color_hex)
    tcPr.append(shd)

def two_up_images(path1, cap1, path2, cap2, width=3.2):
    table = doc.add_table(rows=2, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    r0 = table.rows[0].cells
    r0[0].paragraphs[0].add_run().add_picture(path1, width=Inches(width))
    r0[1].paragraphs[0].add_run().add_picture(path2, width=Inches(width))
    for cell, cap in zip(table.rows[1].cells, [cap1, cap2]):
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cell.paragraphs[0].add_run(cap)
        run.italic = True
        run.font.size = Pt(8)

# =========================================================
# TITLE
# =========================================================
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Who Will Leave Next? A Comparative Study of Decision Tree, KNN, and Naive Bayes "
              "Classifiers for Customer Attrition Prediction")
r.bold = True
r.font.size = Pt(15)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
t.paragraph_format.space_after = Pt(2)

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run("Data Warehousing and Data Mining — Project Report")
r.italic = True
r.font.size = Pt(10)
sub.paragraph_format.space_after = Pt(2)

name = doc.add_paragraph()
name.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = name.add_run("[Your Name] — [Student ID] — [Course/Section] — [Date]")
r.font.size = Pt(9)
r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
name.paragraph_format.space_after = Pt(6)

# =========================================================
# DATASET
# =========================================================
heading("1. Dataset")
para(
    "IBM Telco Customer Churn — a real, publicly available dataset (mirrored on Kaggle and on IBM's own "
    "GitHub at github.com/IBM/telco-customer-churn-on-icp4d). It contains 7,043 customers and 21 attributes: "
    "demographics (gender, senior citizen, partner, dependents), account details (tenure, contract type, "
    "payment method, monthly/total charges), subscribed services (phone, internet, security, streaming add-ons), "
    "and the target label Churn (Yes/No). It was chosen because it is a real business problem (subscription "
    "churn), it is large enough for a reliable train/test split and 5-fold cross-validation, and it mixes "
    "categorical and numeric attributes, which lets the three chosen algorithms be compared fairly."
)

# =========================================================
# ANALYSIS
# =========================================================
heading("2. Analysis")
para(
    "16 categorical and 4 numeric/binary attributes (tenure, MonthlyCharges, TotalCharges, SeniorCitizen). "
    "No duplicate rows and no nulls flagged directly by pandas, but TotalCharges is stored as text and has "
    "11 blank entries. The target class is imbalanced: 26.5% Churn vs 73.5% No Churn (Fig. 1)."
)
two_up_images(f"{FIG}/class_balance.png", "Fig. 1 — Class balance (26.5% churn).",
              f"{FIG}/churn_by_contract.png", "Fig. 2 — Churn by contract type.", width=3.0)
bullets([
    "Fig. 1: classes are imbalanced → accuracy alone would be misleading; Precision/Recall/F1/AUC are used instead.",
    "Fig. 2: month-to-month contracts churn far more than one/two-year contracts — a strong early signal.",
    "Tenure distribution (not shown for space) confirms churners are concentrated in the first few months; "
    "long-tenure customers rarely churn.",
])

# =========================================================
# PREPROCESSING
# =========================================================
heading("3. Preprocessing")
para("Each step below was applied only because it was needed, with a reason:")
bullets([
    "TotalCharges converted to numeric; its 11 blanks all belong to customers with tenure = 0 (not yet billed) "
    "— filled with 0, the factually correct value, not an imputed guess.",
    "customerID dropped — a unique identifier with no predictive value; keeping it would only add noise.",
    "Binary Yes/No columns and gender mapped to 0/1 directly (no extra columns needed for a true binary category).",
    "10 multi-category columns (InternetService, Contract, PaymentMethod, add-on services, etc.) one-hot encoded "
    "with drop_first=True — they have 3+ unordered categories, so one-hot avoids inventing a false ranking, "
    "and dropping the first level removes redundant, collinear columns.",
    "Checked after cleaning: 0 full-row duplicates (customerID made every row unique); after customerID is "
    "dropped, 22 rows share an identical feature profile, which is expected with largely categorical data and "
    "was left as-is since each still represents a genuine, distinct customer.",
    "Stratified 80/20 train/test split (5,634 / 1,409) to preserve the 73/27 class ratio in both sets. A "
    "StandardScaler was fit on the training data only (to avoid leakage) and applied to tenure/MonthlyCharges/"
    "TotalCharges for KNN, which is distance-based; the Decision Tree and Naive Bayes used the unscaled data, "
    "since tree splits and Gaussian likelihoods are unaffected by linear scaling.",
])

# =========================================================
# ALGORITHM
# =========================================================
heading("4. Algorithm")
para(
    "Three algorithms with different inductive biases were compared on the same binary classification task "
    "— a rule-based model, a distance-based model, and a probabilistic model — to see which fits this "
    "mixed categorical/numeric data best, as encouraged by the assignment."
)
bullets([
    "Decision Tree: max_depth and min_samples_leaf grid-searched (5-fold stratified CV, scored by F1, not "
    "accuracy, because of the imbalance) over {3,5,7,10,None} x {1,5,10}. Best: max_depth=5, min_samples_leaf=5 "
    "(CV F1 = 0.577) — limits overfitting; an unconstrained tree would memorise the training set.",
    "KNN: k swept over odd values 1–29 with the same 5-fold CV / F1 criterion (odd values avoid ties). "
    "Best k = 27.",
    "Gaussian Naive Bayes: used with default parameters as a fast probabilistic baseline; included deliberately "
    "even though its feature-independence assumption is unrealistic here (service/billing columns correlate), "
    "to show what that assumption costs in practice.",
])

# =========================================================
# RESULTS AND FINDINGS
# =========================================================
heading("5. Results and Findings")
para("Held-out test-set metrics (n = 1,409), chosen to cover both threshold-based performance (Accuracy/Precision/"
     "Recall/F1) and ranking quality (AUC):")

table = doc.add_table(rows=4, cols=6)
table.style = 'Light Grid Accent 1'
headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]
rows = [
    ["Decision Tree", "0.794", "0.631", "0.540", "0.582", "0.827"],
    ["KNN (k=27)", "0.788", "0.607", "0.570", "0.588", "0.832"],
    ["Naive Bayes", "0.656", "0.427", "0.866", "0.572", "0.810"],
]
for j, h in enumerate(headers):
    set_cell_text(table.rows[0].cells[j], h, bold=True, size=9)
    shade_cell(table.rows[0].cells[j], "1F3A5F")
    table.rows[0].cells[j].paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
for i, row in enumerate(rows, start=1):
    for j, val in enumerate(row):
        set_cell_text(table.rows[i].cells[j], val, size=9)

doc.add_paragraph().paragraph_format.space_after = Pt(1)
two_up_images(f"{FIG}/roc_curves.png", "Fig. 3 — ROC curves (test set).",
              f"{FIG}/feature_importance.png", "Fig. 4 — Decision Tree feature importances.", width=3.0)

para("Findings (each tied to the table/figures above):", bold=True)
bullets([
    "KNN had the best overall balance (F1 = 0.588, AUC = 0.832), narrowly ahead of the Decision Tree "
    "(F1 = 0.582, AUC = 0.827) — both substantially outperform random (AUC = 0.5).",
    "Naive Bayes had far higher recall (0.866) but much lower precision (0.427) and accuracy (0.656): it "
    "catches most true churners but with many false alarms, consistent with its independence assumption being "
    "violated by correlated billing/service columns (Section 4).",
    "Practical implication: if missing a churner is costlier than a wasted retention offer, Naive Bayes's high "
    "recall is attractive despite its false-alarm rate; if offer budget matters more, KNN or the Decision Tree "
    "is the better choice — and the Decision Tree additionally gives interpretable rules for a non-technical "
    "retention team, which KNN cannot.",
    "Tenure (importance 0.424) and fiber-optic internet service (0.359) dominate the Decision Tree's own "
    "feature ranking (Fig. 4), matching Fig. 2 / the EDA: short-tenure fiber customers are the highest-risk group.",
])
para("Limitations:", bold=True)
bullets([
    "Single historical snapshot, no temporal hold-out — cannot confirm these patterns hold for future cohorts.",
    "Metrics report the accuracy/precision/recall trade-off but no explicit business cost (false positive vs. "
    "false negative) was used to pick a final model or decision threshold.",
    "Class imbalance was handled via stratified splitting/CV only; resampling (e.g. SMOTE) or class-weighting "
    "were not tried and could change the ranking — flagged as future work.",
])

heading("AI-Tool Declaration")
para(
    "[Edit this truthfully before submitting.] An AI coding assistant was used to help scaffold boilerplate "
    "code (data loading, preprocessing, plotting, and evaluation syntax) and to help organise this report's "
    "structure. All dataset/algorithm choices, parameter justifications, and the interpretation of results in "
    "Section 5 were reviewed by the author, who can explain every step and every figure in this report."
)

doc.save("../report/Churn_Prediction_Report.docx")
print("report written")
