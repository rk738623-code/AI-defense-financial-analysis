# 🛡️ AI-Driven Defence Budget Forecasting & Allocation Analytics

**Self Project • Jul'26 – Present**

An end-to-end intelligence platform that forecasts India’s defence budget using classical and machine-learning models, explains the drivers with SHAP, answers questions over budget documents via a RAG chatbot, and delivers analyst-benchmarked insights ready for Power BI.

---

## ✨ Key Capabilities

| Capability | Technology | Description |
|------------|------------|-------------|
| **Multi-model Forecasting** | ARIMA, Prophet, XGBoost | Generate 3–7 year ahead forecasts of the defence budget |
| **Macro Drivers** | GDP Growth, USD-INR | Explicitly incorporate economic context into Prophet & XGBoost |
| **Explainability** | SHAP (TreeSHAP) | Global & local feature attributions for the XGBoost model |
| **RAG Chatbot** | LangChain + FAISS + local LLaMA | Query budget speeches, parliamentary reports & modernisation documents |
| **LLM Summarization** | Hugging Face causal LM | On-demand summarization of uploaded budget-related texts |
| **Analyst Benchmarking** | GlobalData / Janes style projections | Side-by-side comparison of AI forecasts vs external analyst views |
| **Power BI Ready** | Clean CSV + DAX blueprint | One-click import dataset and dashboard design guide |

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────┐
                    │   Streamlit Multi-Tab App   │
                    └─────────────┬───────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        │                         │                         │
        ▼                         ▼                         ▼
┌───────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ Forecasting   │       │  RAG Chatbot    │       │  Dashboard /    │
│ Lab           │       │  (LangChain +   │       │  Power BI       │
│               │       │   FAISS)        │       │  Export         │
│ • ARIMA       │       │                 │       │                 │
│ • Prophet     │       │  Budget Docs &  │       │  Actual vs      │
│ • XGBoost     │       │  Speeches       │       │  Model vs       │
│ • SHAP        │       │  Vector Index   │       │  Analyst        │
└───────────────┘       └─────────────────┘       └─────────────────┘
```

---

## 📂 Project Structure

```
ai-defence-budget-forecasting/
├── app.py                          # Main Streamlit application
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── data/
│   ├── defence_budget_historical.csv
│   ├── analyst_projections.csv
│   ├── macro_future.csv
│   └── documents/                  # Source texts for RAG
│       ├── budget_speech_2024.txt
│       ├── defence_budget_analysis_2023.txt
│       ├── parliamentary_standing_committee_excerpt.txt
│       └── modernisation_priorities_2025.txt
├── src/
│   ├── forecasting/
│   │   ├── arima_model.py
│   │   ├── prophet_model.py
│   │   ├── xgboost_model.py
│   │   └── shap_explainer.py
│   ├── rag/
│   │   ├── vectorstore.py
│   │   └── chatbot.py
│   └── utils/
├── powerbi/
│   ├── budget_for_powerbi.csv
│   └── README_PowerBI.md           # Full dashboard blueprint + DAX
├── notebooks/                      # (optional exploratory work)
└── samples/
```

---

## 🚀 Quick Start

### 1. Clone & setup

```bash
git clone https://github.com/YOUR_USERNAME/ai-defence-budget-forecasting.git
cd ai-defence-budget-forecasting

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the application

```bash
streamlit run app.py
```

The first launch will:
- Download the embedding model (`all-MiniLM-L6-v2`)
- Build the FAISS index from the documents in `data/documents/`
- (On first RAG query) download the TinyLlama generation model

Subsequent runs are much faster thanks to Streamlit caching and the persisted FAISS index.

---

## 📈 Forecasting Lab

1. Choose forecast horizon (3–7 years)
2. Optionally change ARIMA order
3. Click **Run All Models**
4. View:
   - Interactive Plotly chart (Actual + ARIMA + Prophet + XGBoost + Analyst Consensus)
   - Validation metrics for XGBoost (MAPE, RMSE)
   - Downloadable forecast table

**Models**
- **ARIMA** – classical univariate time-series
- **Prophet** – additive model with GDP Growth & USD-INR as extra regressors
- **XGBoost** – gradient boosting on lagged budget + rolling statistics + macro features (recursive multi-step forecast)

---

## 🧠 SHAP Explainability

After running the Forecasting Lab, switch to the SHAP tab to see:

- Global feature importance ranked by mean absolute SHAP value
- Clear interpretation of how lag features and macro drivers influence the predicted budget

---

## 💬 RAG Chatbot (LangChain + FAISS)

- Ask natural-language questions about the indexed budget documents
- View the exact retrieved chunks for full transparency
- Upload any additional `.txt` file for on-the-fly LLM summarization

**Example questions**
- “What was the capital outlay in the 2024 budget speech?”
- “What modernisation priorities are listed for 2025-2030?”
- “What concerns did the Parliamentary Standing Committee raise?”

---

## 📊 Benchmark Dashboard & Power BI

The fourth tab provides an interactive “Power-BI-style” view that overlays model forecasts on GlobalData and Janes projections.

For a full Power BI experience:

1. Download `powerbi/budget_for_powerbi.csv`
2. Follow the detailed instructions and DAX measures in `powerbi/README_PowerBI.md`
3. Build executive KPI cards, line charts by Source, and variance tables

---

## 🛠️ Tech Stack

| Layer              | Tools                                              |
|--------------------|----------------------------------------------------|
| Forecasting        | statsmodels (ARIMA), Prophet, XGBoost, scikit-learn|
| Explainability     | SHAP                                               |
| RAG / LLM          | LangChain, FAISS, sentence-transformers, Transformers (TinyLlama) |
| Visualisation      | Plotly, Streamlit                                  |
| Dashboard          | Power BI (via exported CSV + blueprint)            |
| Language           | Python 3.10+                                       |

---

## 📊 Sample Data Notes

- Historical figures are **illustrative** (inspired by real Indian defence budget magnitudes) for demonstration purposes.
- Analyst projections (GlobalData / Janes) are **simulated** in a realistic growth band.
- All documents in `data/documents/` are synthetic extracts created for this self-project.

In a production setting you would replace these with official budget documents, actual time-series from MoD / RBI / MOSPI, and licensed analyst data feeds.

---

## 🤝 Extending the Project

Ideas for further development:
- Add capital vs revenue split forecasting
- Incorporate more macro variables (fiscal deficit, oil price, geopolitical risk indices)
- Switch the generator LLM to a stronger model or an API (OpenAI / Groq / etc.)
- Schedule automated re-training and Power BI dataset refresh
- Deploy the Streamlit app to Streamlit Community Cloud or Hugging Face Spaces

---

## 📄 License

MIT License – see [LICENSE](LICENSE)

---

**Built with LangChain, FAISS, Prophet, XGBoost, SHAP & Streamlit**  
*AI-Driven Defence Budget Forecasting & Allocation Analytics – Self Project (Jul'26 – Present)*
