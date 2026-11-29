# ReviewCheck - Fake Review Detector

A web app that estimates whether a review is fake. It combines:
- a free LLM (Groq) with prompt-based zero-shot detection,
- rule-based reviewer and duplicate signals,
- an optional model you train yourself (TF-IDF + logistic regression),
- bulk CSV upload, an accuracy test, and a history dashboard.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# open .env and paste your free key from https://console.groq.com/keys
python app.py
```
Open http://localhost:5000.

## Train your own model
Open the **Accuracy test** tab, upload a labeled CSV (`review` + `label` columns, or the public
"Fake Reviews Dataset" with `text_` + `CG/OR`). The model is saved locally as `review_model.pkl`.

## Notes
- Results are AI estimates, not proof.
- Your key lives only in `.env`, which is git-ignored.
