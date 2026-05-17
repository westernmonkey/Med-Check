# MedCheck

AI-assisted **drug and supplement interaction checker**. You enter 2–5 names; the app loads **FDA drug label** interaction text from the [OpenFDA](https://open.fda.gov/) API, then **GPT-4o** summarizes each pair with severity, plain-language explanation, mechanism, symptoms to watch, and a recommendation. Responses use **Structured Outputs** (Pydantic) so the JSON shape is reliable.

## Setup

1. **Python 3.11+** recommended.

2. Create a virtual environment and install dependencies:

   ```bash
   cd medcheck
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **API key** — copy `.env.example` to `.env` and set your OpenAI key:

   ```bash
   cp .env.example .env
   # Edit .env: OPENAI_API_KEY=sk-...
   ```

   Do not commit `.env`.

4. Run the app:

   ```bash
   python app.py
   ```

   Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## How it works

1. `POST /analyze` with JSON `{ "drugs": ["Drug A", "Drug B", ...] }` (2–5 names).
2. For each drug, OpenFDA `drug/label.json` is queried; the `drug_interactions` field is used when present.
3. All unordered pairs are analyzed; each pair is sent to **gpt-4o-2024-08-06** with both labels’ interaction text.
4. The UI shows one card per pair with color-coded severity and links to FDA Drug Approvals and Documents search.

## Disclaimer

This tool is for **education and discussion only**. It is **not** medical advice. Always consult a qualified clinician or pharmacist about medications and supplements.
