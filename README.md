# AI Resume Shortlister — % Fit

A Streamlit app that ranks resumes against a Job Description and outputs a **Percentage Fit (0–100)** with explainability. 
It supports department fit, budget fit (₹ LPA), role/title fit, experience bands, minimum qualification, and an optional tier bonus.

## Features
- Sentence-transformers embeddings for semantic JD↔resume similarity
- Skill coverage from a comma-separated list
- Experience and budget **soft band** scoring (no hard rejects)
- Qualification mapping (Bachelors, Masters, MBA, PhD)
- Optional **Tier-1 / Tier-2** bonus (small, for tie-breaking)
- CSV export of results with component scores

## Quickstart (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the local URL shown by Streamlit.

## Deploy to Streamlit Cloud
1. Push these files to a GitHub repo.
2. Go to Streamlit Cloud → "New app" → pick your repo, branch, `app.py`.
3. Deploy. (Make sure your repo has `requirements.txt`.)

## Deploy to Hugging Face Spaces
1. Create a new **Space** → Choose **Streamlit** template.
2. Upload `app.py` and `requirements.txt`.
3. The Space will build and give you a hosted URL.

## Candidate Metadata CSV
Upload an optional CSV with columns:
```
file,expected_ctc_lpa,highest_qualification,years_exp,role_titles,tier
```
- `file` must match the uploaded resume filenames.
- Example in `sample_metadata.csv`.

## Notes
- Model: `sentence-transformers/all-MiniLM-L6-v2` (small, fast, good baseline).
- For fairness, keep the tier bonus small or disabled and audit component scores periodically.