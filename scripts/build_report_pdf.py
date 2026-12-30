from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                 Image, ListFlowable, ListItem, KeepTogether)

FIG = "../report/figures"
NAVY = colors.HexColor("#1F3A5F")
GREY = colors.HexColor("#595959")

doc = SimpleDocTemplate(
    "../report/Churn_Prediction_Report.pdf",
    pagesize=A4,
    topMargin=0.45 * inch, bottomMargin=0.45 * inch,
    leftMargin=0.55 * inch, rightMargin=0.55 * inch,
)

title_style = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15,
                              leading=18, alignment=TA_CENTER, textColor=NAVY, spaceAfter=2)
sub_style = ParagraphStyle("sub", fontName="Helvetica-Oblique", fontSize=9.5,
                             alignment=TA_CENTER, spaceAfter=1)
name_style = ParagraphStyle("name", fontName="Helvetica", fontSize=8.5,
                              alignment=TA_CENTER, textColor=GREY, spaceAfter=8)
h_style = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=11.5,
                           textColor=NAVY, spaceBefore=7, spaceAfter=3)
body_style = ParagraphStyle("body", fontName="Helvetica", fontSize=9.3, leading=12,
                              alignment=TA_JUSTIFY, spaceAfter=3)
bold_body = ParagraphStyle("boldbody", parent=body_style, fontName="Helvetica-Bold")
bullet_style = ParagraphStyle("bullet", fontName="Helvetica", fontSize=9, leading=11.3,
                                alignment=TA_JUSTIFY, spaceAfter=1, leftIndent=10)
caption_style = ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=8,
                                 alignment=TA_CENTER, textColor=GREY, spaceAfter=4)
cell_style = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.8, leading=10.5)
cell_head = ParagraphStyle("cellh", parent=cell_style, fontName="Helvetica-Bold",
                             textColor=colors.white, alignment=TA_CENTER)

flow = []

def heading(text):
    flow.append(Paragraph(text, h_style))

def body(text):
    flow.append(Paragraph(text, body_style))

def bullets(items):
    flow.append(ListFlowable(
        [ListItem(Paragraph(i, bullet_style), bulletColor=NAVY, value="•") for i in items],
        bulletType="bullet", leftIndent=12, bulletFontSize=8,
    ))

def two_up(path1, cap1, path2, cap2, w=2.55 * inch, h=1.95 * inch):
    img1 = Image(path1, width=w, height=h)
    img2 = Image(path2, width=w, height=h)
    t = Table(
        [[img1, img2],
         [Paragraph(cap1, caption_style), Paragraph(cap2, caption_style)]],
        colWidths=[w + 6, w + 6],
    )
    t.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    flow.append(t)

# =========================================================
# TITLE
# =========================================================
flow.append(Paragraph(
    "Who Will Leave Next? A Comparative Study of Decision Tree, KNN, and Naive Bayes Classifiers "
    "for Customer Attrition Prediction",
    title_style))
flow.append(Paragraph("Data Warehousing and Data Mining — Project Report", sub_style))
flow.append(Paragraph("[Your Name] &nbsp;—&nbsp; [Student ID] &nbsp;—&nbsp; [Course/Section] &nbsp;—&nbsp; [Date]",
                       name_style))

# =========================================================
# 1. DATASET
# =========================================================
heading("1. Dataset")
body(
    "IBM Telco Customer Churn — a real, publicly available dataset (mirrored on Kaggle and on IBM's own "
    "GitHub at github.com/IBM/telco-customer-churn-on-icp4d). It contains 7,043 customers and 21 attributes: "
    "demographics (gender, senior citizen, partner, dependents), account details (tenure, contract type, "
    "payment method, monthly/total charges), subscribed services (phone, internet, security, streaming add-ons), "
    "and the target label Churn (Yes/No). It was chosen because it is a real business problem (subscription "
    "churn), it is large enough for a reliable train/test split and 5-fold cross-validation, and it mixes "
    "categorical and numeric attributes, letting the three chosen algorithms be compared fairly."
)

# =========================================================
# 2. ANALYSIS
# =========================================================
heading("2. Analysis")
body(
    "16 categorical and 4 numeric/binary attributes (tenure, MonthlyCharges, TotalCharges, SeniorCitizen). "
    "No duplicate rows and no nulls flagged directly by pandas, but TotalCharges is stored as text and has "
    "11 blank entries. The target class is imbalanced: 26.5% Churn vs 73.5% No Churn (Fig. 1)."
)
two_up(f"{FIG}/class_balance.png", "Fig. 1 — Class balance (26.5% churn).",
       f"{FIG}/churn_by_contract.png", "Fig. 2 — Churn by contract type.")
bullets([
    "Fig. 1: classes are imbalanced &rarr; accuracy alone would be misleading; Precision/Recall/F1/AUC are used instead.",
    "Fig. 2: month-to-month contracts churn far more than one/two-year contracts — a strong early signal.",
    "Tenure distribution (not shown, for space) confirms churners are concentrated in the first few months; "
    "long-tenure customers rarely churn.",
])

# =========================================================
# 3. PREPROCESSING
# =========================================================
heading("3. Preprocessing")
body("Each step below was applied only because it was needed, with a reason:")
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
# 4. ALGORITHM
# =========================================================
heading("4. Algorithm")
body(
    "Three algorithms with different inductive biases were compared on the same binary classification task "
    "— a rule-based model, a distance-based model, and a probabilistic model — to see which fits this "
    "mixed categorical/numeric data best, as encouraged by the assignment."
)
bullets([
    "<b>Decision Tree:</b> max_depth and min_samples_leaf grid-searched (5-fold stratified CV, scored by F1, "
    "not accuracy, because of the imbalance) over {3,5,7,10,None} x {1,5,10}. Best: max_depth=5, "
    "min_samples_leaf=5 (CV F1 = 0.577) — limits overfitting; an unconstrained tree would memorise the training set.",
    "<b>KNN:</b> k swept over odd values 1–29 with the same 5-fold CV / F1 criterion (odd values avoid ties). "
    "Best k = 27.",
    "<b>Gaussian Naive Bayes:</b> used with default parameters as a fast probabilistic baseline; included "
    "deliberately even though its feature-independence assumption is unrealistic here (service/billing columns "
    "correlate), to show what that assumption costs in practice.",
])

# =========================================================
# 5. RESULTS AND FINDINGS
# =========================================================
heading("5. Results and Findings")
body(
    "Held-out test-set metrics (n = 1,409), covering both threshold-based performance (Accuracy/Precision/"
    "Recall/F1) and ranking quality (AUC):"
)

headers = ["Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]
rows = [
    ["Decision Tree", "0.794", "0.631", "0.540", "0.582", "0.827"],
    ["KNN (k=27)", "0.788", "0.607", "0.570", "0.588", "0.832"],
    ["Naive Bayes", "0.656", "0.427", "0.866", "0.572", "0.810"],
]
table_data = [[Paragraph(h, cell_head) for h in headers]]
for r in rows:
    table_data.append([Paragraph(r[0], cell_style)] + [Paragraph(v, ParagraphStyle(
        "num", parent=cell_style, alignment=TA_CENTER)) for v in r[1:]])
res_table = Table(table_data, colWidths=[1.3 * inch] + [0.85 * inch] * 5, hAlign="CENTER")
res_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBBBBB")),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
]))
flow.append(res_table)
flow.append(Spacer(1, 4))

two_up(f"{FIG}/roc_curves.png", "Fig. 3 — ROC curves (test set).",
       f"{FIG}/feature_importance.png", "Fig. 4 — Decision Tree feature importances.")

flow.append(Paragraph("Findings (each tied to the table/figures above):", bold_body))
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
flow.append(Paragraph("Limitations:", bold_body))
bullets([
    "Single historical snapshot, no temporal hold-out — cannot confirm these patterns hold for future cohorts.",
    "Metrics report the accuracy/precision/recall trade-off but no explicit business cost (false positive vs. "
    "false negative) was used to pick a final model or decision threshold.",
    "Class imbalance was handled via stratified splitting/CV only; resampling (e.g. SMOTE) or class-weighting "
    "were not tried and could change the ranking — flagged as future work.",
])

flow.append(Spacer(1, 6))
flow.append(Paragraph("AI-Tool Declaration", h_style))
body(
    "[Edit this truthfully before submitting.] An AI coding assistant was used to help scaffold boilerplate "
    "code (data loading, preprocessing, plotting, and evaluation syntax) and to help organise this report's "
    "structure. All dataset/algorithm choices, parameter justifications, and the interpretation of results in "
    "Section 5 were reviewed by the author, who can explain every step and every figure in this report."
)

doc.build(flow)
print("pdf written")
