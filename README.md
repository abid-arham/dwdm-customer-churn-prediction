# DWDM Churn Prediction — Instructions for Teammates

This is the instruction file. If you just cloned this repo, start here.
(There's also a `context.md` in this same folder — that one is a deeper, more
technical handoff doc meant to brief an AI assistant or a very curious reader.
This file is the short, practical version: what to do, in order.)

## 1. What this project is

**Title:** "Who Will Leave Next? A Comparative Study of Decision Tree, KNN, and
Naive Bayes Classifiers for Customer Attrition Prediction"

A DWDM course mini-project. We use the IBM Telco Customer Churn dataset
(7,043 customers) to predict which customers will stop using the service,
comparing three classifiers: Decision Tree, KNN, and Naive Bayes.

Everything is already built and already runs: the dataset is downloaded, the
notebook is written and executed, and the report (PDF, 2 pages) is generated
from the notebook's real output. You are not starting from zero — you're
reviewing, personalizing, and preparing for the viva.

## 2. Get set up (5 minutes)

```bash
git clone https://github.com/abid-arham/dwdm-customer-churn-prediction.git
cd dwdm-customer-churn-prediction
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

That's it — `.venv` is your own local environment; it's gitignored, so nothing
about it gets pushed or shared.

## 3. Look at what's here, in this order

1. **Read the report first:** [`report/Churn_Prediction_Report.pdf`](report/Churn_Prediction_Report.pdf)
   — 2 pages, this is what gets submitted. It already has the title, dataset
   description, analysis, preprocessing, algorithm choices, and results/findings.
2. **Then open the notebook:** `notebooks/churn_analysis.ipynb` — this is where
   every number in the report actually comes from. Open it with:
   ```bash
   .venv/bin/jupyter notebook notebooks/churn_analysis.ipynb
   ```
   It's already fully executed (you'll see outputs/plots without re-running
   anything), but you can re-run it yourself to confirm the numbers are real
   (Kernel → Restart & Run All).
3. **Skim `context.md`** if you want the full written-out findings, the exact
   grading rubric, and the reasoning behind every preprocessing/algorithm
   decision, without having to read the notebook cell-by-cell.

## 4. What YOU still need to do before submission

- [ ] **Fill in the author line.** The report currently has
      `[Your Name] — [Student ID] — [Course/Section] — [Date]` as a placeholder
      on page 1. Decide whose name(s) go there and edit it — see Section 5
      below for exactly how.
- [ ] **Edit the AI-Tool Declaration truthfully.** At the end of the report
      there's a paragraph starting "[Edit this truthfully before submitting.]"
      — it currently describes AI use in general terms. Rewrite it to say
      exactly what was and wasn't AI-assisted, since this is graded on
      academic-integrity terms, not just content. Don't leave the bracketed
      instruction text in the final PDF.
- [ ] **Rehearse the viva** (8 of the 20 total marks — the single biggest
      component). Be ready to explain, without notes:
      - Why `max_depth=5` / `min_samples_leaf=5` for the Decision Tree, and
        why `k=27` for KNN (both chosen by 5-fold CV, scored on F1 not
        accuracy — know why F1 was the right call here).
      - Why each preprocessing step was done (TotalCharges blanks, dropping
        customerID, one-hot vs. binary encoding, why only KNN needed scaling).
      - How precision/recall/F1/AUC are actually computed — be able to do it
        by hand on a small example, not just quote the numbers.
      - Why Naive Bayes has high recall but low precision here (independence
        assumption violated by correlated billing/service columns).
- [ ] **Decide on the dataset's DOI status.** The guideline says a DOI is
      *preferred* but not required. We're using the well-known Kaggle/IBM
      mirror, which has no formal DOI. If you want to close that gap, a
      DOI-bearing Mendeley mirror with the same columns could be swapped in
      — but this is optional, not a blocker.
- [ ] **Re-check the page count** after any edit to the report — the hard
      limit is 3 pages (we're currently at 2, so there's a little headroom,
      but don't assume it stays that way after adding your name/declaration
      edits). See Section 5 for the command.

## 5. How to actually edit the report

The PDF and DOCX are **generated files** — don't hand-edit them directly,
because regenerating will overwrite your changes. Instead, edit the
generator script and regenerate:

```bash
# 1. Edit the title/author block or any section text in:
#    scripts/build_report_pdf.py   (generates the PDF)
#    scripts/build_report.py       (generates the DOCX)
# Both have the same content — keep them in sync if you change one.

# 2. Regenerate both from the project root:
cd notebooks
../.venv/bin/python ../scripts/build_report_pdf.py
../.venv/bin/python ../scripts/build_report.py
cd ..

# 3. Check the page count is still ≤ 3:
pdfinfo report/Churn_Prediction_Report.pdf | grep Pages
```

If you change the *analysis itself* (different preprocessing, different model
parameters, etc.), you'll need to edit `scripts/build_notebook.py` instead,
regenerate and re-execute the notebook, and then update the numbers hardcoded
into the report scripts to match. Full details on this are in `context.md`,
Section 4.

## 6. Submission checklist (from the course guideline)

The final submission needs all three of:
- [ ] PDF report, max 3 pages, section order: Title → Dataset → Analysis →
      Preprocessing → Algorithm → Results and Findings. ✅ structure already correct.
- [ ] The code notebook, running top-to-bottom with no manual steps. ✅ already verified.
- [ ] The dataset itself or a link to it. ✅ included in `data/`.
- No presentation is required — don't build one.

## 7. Questions?

If something here doesn't make sense, `context.md` has the longer-form
explanation for almost everything, including the full grading rubric text and
a line-by-line summary of what the data actually showed. If you're still
stuck, the original chat that built this project (with an AI assistant) has
the full reasoning trail, in case that's accessible to you too.
