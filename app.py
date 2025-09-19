import io, re, json, math, os
import streamlit as st
import pdfplumber
from docx import Document
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import difflib

from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# ---------------- Config ----------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

# ------------- Text Readers -------------
def read_pdf(file_bytes: bytes) -> str:
    text = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for p in pdf.pages:
            content = p.extract_text() or ""
            text.append(content)
    return "\n".join(text)

def read_docx(file_bytes: bytes) -> str:
    f = io.BytesIO(file_bytes)
    doc = Document(f)
    return "\n".join([p.text for p in doc.paragraphs])

def read_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")

def extract_text(upload) -> str:
    name = upload.name.lower()
    data = upload.read()
    if name.endswith(".pdf"):
        return read_pdf(data)
    if name.endswith(".docx"):
        return read_docx(data)
    return read_txt(data)  # .txt / fallback

# ------------- NLP Helpers --------------
def clamp01(x): 
    return max(0.0, min(1.0, float(x)))

def to_percent(x): 
    return max(0, min(100, int(round(100*float(x)))))

def normalize_skill(s: str) -> str:
    return re.sub(r'[^a-z0-9#+]', ' ', s.lower()).strip()

def skill_coverage(jd_req: List[str], resume_text: str) -> Tuple[float, List[str]]:
    rt = normalize_skill(resume_text)
    found = []
    need = [normalize_skill(s) for s in jd_req if str(s).strip()]
    for sk in need:
        if sk and sk in rt:
            found.append(sk)
    cov = (len(found) / len(need)) if need else 0.0
    return cov, sorted(set(found))

def years_of_experience(text: str) -> float:
    yrs = re.findall(r'(\d+(?:\.\d+)?)\s*\+?\s*years?', text.lower())
    vals = [float(x) for x in yrs]
    return max(vals) if vals else 0.0

QUAL_ORDER = ["Bachelors", "Masters", "MBA", "PhD"]
QUAL_SCORE = {q: i for i, q in enumerate(QUAL_ORDER)}  # Bachelors=0 ... PhD=3

def qual_fit(min_required: str, cand: str) -> float:
    if not min_required: 
        return 1.0
    cand = cand.strip()
    # normalize common aliases
    aliases = {"pgdm": "MBA", "m.tech": "Masters", "b.tech": "Bachelors"}
    cand = aliases.get(cand.lower(), cand)
    return 1.0 if QUAL_SCORE.get(cand, -1) >= QUAL_SCORE.get(min_required, 0) else 0.0

def soft_band_fit(value: float, low: float, high: float, widen: float = 0.2) -> float:
    if (low is None and high is None) or (low == 0 and high == 0):
        return 1.0
    if value is None:
        return 0.0
    if high is None or high <= 0:
        high = low
    if low <= value <= high:
        return 1.0
    rng = max(1.0, high - low)
    margin = max(1.0, widen * rng)
    if value < low:
        return max(0.0, 1 - (low - value)/margin)
    else:
        return max(0.0, 1 - (value - high)/margin)

def fuzzy_match_score(a: str, b: str) -> float:
    a = (a or "").lower().strip()
    b = (b or "").lower().strip()
    if not a or not b: 
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()

def role_fit_score(jd_role: str, cand_roles: str) -> float:
    if not jd_role or not cand_roles:
        return 0.0
    parts = [r.strip() for r in re.split(r"[;|,/]", cand_roles) if r.strip()]
    if not parts:
        return fuzzy_match_score(jd_role, cand_roles)
    return max(fuzzy_match_score(jd_role, p) for p in parts)

def dept_fit_score(jd_dept: str, resume_text: str, cand_roles: str) -> float:
    base = fuzzy_match_score(jd_dept, resume_text)
    bonus = 0.0
    if cand_roles:
        bonus = 0.2 * role_fit_score(jd_dept, cand_roles)
    return clamp01(base + bonus)

def tier_bonus_score(tier: str, enable: bool, cap: float = 0.05) -> float:
    if not enable: 
        return 0.0
    t = (tier or "").strip().lower()
    if t == "tier-1": 
        return cap
    if t == "tier-2": 
        return cap * 0.5
    return 0.0

# --------------- UI ---------------------
st.set_page_config(page_title="AI Resume Shortlister (% Fit)", layout="wide")
st.title("AI Resume Shortlister — Percentage Fit")
st.caption("Upload resumes and optional candidate metadata; paste your JD; get ranked % Fit with explainability.")

st.subheader("1) Paste Job Description")
jd_text = st.text_area("Job Description", height=200, placeholder="Paste the JD here...")

st.subheader("2) Required Skills (comma-separated)")
skills_csv = st.text_input("Skills", value="python, sql, excel, power bi, tableau")
required_skills = [s.strip() for s in skills_csv.split(",") if s.strip()]

col0, col01 = st.columns(2)
with col0:
    jd_department = st.text_input("Department (optional)", value="")
    jd_role_title = st.text_input("Role Title (optional)", value="")
with col01:
    jd_min_exp = st.number_input("Min Years Exp", min_value=0.0, value=0.0, step=0.5)
    jd_max_exp = st.number_input("Max Years Exp", min_value=0.0, value=0.0, step=0.5)

colb1, colb2 = st.columns(2)
with colb1:
    jd_budget_min = st.number_input("Budget Min (₹ LPA)", min_value=0.0, value=0.0, step=0.5)
with colb2:
    jd_budget_max = st.number_input("Budget Max (₹ LPA)", min_value=0.0, value=0.0, step=0.5)

colq1, colq2 = st.columns(2)
with colq1:
    min_qualification = st.selectbox("Minimum Qualification", options=["", "Bachelors", "Masters", "MBA", "PhD"], index=0)
with colq2:
    enable_tier_bonus = st.checkbox("Enable Tier Bonus (tie-breaker, small)", value=False)

st.subheader("3) Upload Resumes (PDF/DOCX/TXT)")
uploads = st.file_uploader("Upload one or more files", type=["pdf", "docx", "txt"], accept_multiple_files=True)

st.subheader("4) Optional: Upload Candidate Metadata (CSV)")
st.caption("CSV columns: file, expected_ctc_lpa, highest_qualification, years_exp, role_titles, tier")
meta_file = st.file_uploader("Upload metadata CSV", type=["csv"], accept_multiple_files=False)

meta_df = None
if meta_file is not None:
    try:
        meta_df = pd.read_csv(meta_file).fillna("")
        meta_df["file_key"] = meta_df["file"].astype(str).str.strip().str.lower()
        st.success("Metadata loaded.")
    except Exception as e:
        st.error(f"CSV read error: {e}")

st.subheader("5) Weights (tune as needed)")
w1 = st.slider("Semantic Similarity", 0.0, 1.0, 0.40, 0.01)
w2 = st.slider("Skill Coverage", 0.0, 1.0, 0.20, 0.01)
w3 = st.slider("Role Fit", 0.0, 1.0, 0.10, 0.01)
w4 = st.slider("Experience Fit", 0.0, 1.0, 0.10, 0.01)
w5 = st.slider("Budget Fit", 0.0, 1.0, 0.08, 0.01)
w6 = st.slider("Qualification Fit", 0.0, 1.0, 0.07, 0.01)
w7 = st.slider("Department Fit", 0.0, 1.0, 0.05, 0.01)
st.caption("Weights are normalized automatically. Tier bonus is applied after weighting.")

if st.button("Score Resumes") and jd_text and uploads:
    model = load_model()
    jd_emb = model.encode([jd_text], normalize_embeddings=True)  # 1 x d

    results = []
    total_w = w1 + w2 + w3 + w4 + w5 + w6 + w7
    if total_w <= 0:
        total_w = 1.0

    for up in uploads:
        try:
            txt = extract_text(up)

            # 1) Embedding similarity
            res_emb = model.encode([txt], normalize_embeddings=True)
            cos = float(cosine_similarity(res_emb, jd_emb)[0][0])      # -1..1
            sim01 = (cos + 1.0) / 2.0                                  # 0..1

            # 2) Skills
            cov, found = skill_coverage(required_skills, txt)

            # Defaults derived from resume text
            cand_years = years_of_experience(txt)
            expected_ctc = None
            cand_qual = ""
            cand_roles = ""
            cand_tier  = ""

            # Override/augment via metadata CSV if provided
            if meta_df is not None:
                key = up.name.strip().lower()
                row = meta_df[meta_df["file_key"] == key]
                if not row.empty:
                    r0 = row.iloc[0]
                    try:
                        expected_ctc = float(r0.get("expected_ctc_lpa", "") or 0) or None
                    except:
                        expected_ctc = None
                    cand_qual    = str(r0.get("highest_qualification", "")).strip()
                    try:
                        cand_years = float(r0.get("years_exp", "") or cand_years)
                    except:
                        pass
                    cand_roles   = str(r0.get("role_titles", "")).strip()
                    cand_tier    = str(r0.get("tier", "")).strip()

            # 3) Component fits
            # Experience fit using band
            exp_fit = 1.0
            if jd_min_exp > 0 or jd_max_exp > 0:
                low = jd_min_exp
                high = jd_max_exp if jd_max_exp > 0 else jd_min_exp
                exp_fit = soft_band_fit(cand_years, low, high, widen=0.4)

            # Budget fit using soft band (penalize missing expected_ctc slightly)
            budget_fit = 1.0
            if jd_budget_min > 0 or jd_budget_max > 0:
                lowb = jd_budget_min
                highb = jd_budget_max if jd_budget_max > 0 else jd_budget_min
                val = expected_ctc if expected_ctc is not None else (lowb + highb)/2 if (lowb+highb)>0 else 10**9
                budget_fit = soft_band_fit(val, lowb, highb, widen=0.5)

            qfit = qual_fit(min_qualification, cand_qual)
            rfit = role_fit_score(jd_role_title, cand_roles)
            dfit = dept_fit_score(jd_department, txt, cand_roles)

            # Weighted aggregation
            base = (w1*sim01 + w2*cov + w3*rfit + w4*exp_fit + w5*budget_fit + w6*qfit + w7*dfit) / total_w
            final = clamp01(base + tier_bonus_score(cand_tier, enable_tier_bonus, cap=0.05))

            results.append({
                "file": up.name,
                "percent_fit": to_percent(final),
                "similarity": round(sim01, 3),
                "skill_coverage": round(cov, 3),
                "role_fit": round(rfit, 3),
                "exp_fit": round(exp_fit, 3),
                "budget_fit": round(budget_fit, 3),
                "qualification_fit": round(qfit, 3),
                "dept_fit": round(dfit, 3),
                "years_detected": cand_years,
                "expected_ctc_lpa": expected_ctc,
                "highest_qualification": cand_qual,
                "role_titles": cand_roles,
                "tier": cand_tier,
                "skills_found": ", ".join(found)
            })
        except Exception as e:
            results.append({"file": up.name, "error": str(e), "percent_fit": 0})

    # Sort & show
    results.sort(key=lambda r: r.get("percent_fit", 0), reverse=True)
    df = pd.DataFrame(results)
    st.subheader("Results")
    st.dataframe(df, use_container_width=True)

    st.download_button(
        label="Download Results (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="shortlist_results.csv",
        mime="text/csv"
    )

    st.markdown("""
**Bands**  
- ✅ 80–100: Strong match  
- ⚠️ 60–79: Medium match (manual review)  
- ❌ <60: Weak match
""")
else:
    st.info("Paste a JD, upload at least one resume, then click **Score Resumes**.")