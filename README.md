<div align="center">

# 📚 DocuMind

**Chat with your documents. Every answer points to the exact page it came from.**

### 🚀 Live app: [documind-aviral.streamlit.app](https://documind-aviral.streamlit.app/)

<a href="https://documind-aviral.streamlit.app/"><img src="https://img.shields.io/badge/▶%20Try%20the%20live%20app-documind--aviral.streamlit.app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Try the live app"></a>

<sub>Free hosting puts the app to sleep when nobody uses it. If you see a "Zzzz" page, click the button and it is back in about a minute.</sub>

<br><br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-LLM%20%2B%20embeddings-4285F4?style=flat-square&logo=googlegemini&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-hybrid%20search-6E40C9?style=flat-square)
![OCR](https://img.shields.io/badge/OCR-Tesseract-5A5A5A?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

</div>

> [!TIP]
> ### 🚀 Live app → **[documind-aviral.streamlit.app](https://documind-aviral.streamlit.app/)**
> Open it in your browser, no install needed.

[![DocuMind answering a question about India's budget, with page-level sources](assets/screenshot.png)](https://documind-aviral.streamlit.app/)

<sub>Asked: <i>"How much is capital expenditure in 2026-27 compared to 2025-26?"</i> → ₹11.2 lakh crore → ₹12.2 lakh crore, with the exact source passages.</sub>

---

## ✨ What it does

| | Feature | Details |
|:-:|---|---|
| 📂 | **Any document** | PDFs, Word files, text files, and scanned pages or photos (read with OCR). |
| 💬 | **Ask in plain language** | English, Hindi or Hinglish. Follow-up questions keep the context of the chat. |
| 📌 | **Answers you can check** | Every fact carries a source number like **[2]**, and each source shows the file and page with the original text. |
| 🙅 | **Says "not in the documents"** | If the answer isn't in your files, it tells you instead of making something up. |
| 🧭 | **Themes across all files** | Finds the main themes running through every document and lists which files discuss each one. |
| 🔒 | **Private per user** | Each visitor's files live only in their own session and disappear when the tab closes. |

> **No files handy?** One click loads India's Union Budget speeches for 2025-26 and 2026-27. Try *"How did capital expenditure change from 2025 to 2026?"*

---

## 🔍 How it works

```mermaid
flowchart LR
    A[📄 Files] --> B[Read text<br/>pdfplumber · OCR]
    B --> C[Chunks<br/>with file + page]
    C --> D[Keyword index<br/>BM25]
    C --> E[Meaning index<br/>Gemini embeddings]
    Q[❓ Question] --> D & E
    D & E --> F[Merge rankings<br/>reciprocal rank fusion]
    F --> G[Top 6 chunks]
    G --> H[Gemini answers<br/>with citations]
```

- **Two searches, one ranking.** Keyword search (BM25) catches exact names and numbers like *"Biopharma SHAKTI"* or *"₹12.2 lakh crore"*; meaning search (embeddings) catches questions phrased differently from the text. Their rankings are merged with reciprocal rank fusion.
- **Page-level sources.** Every chunk keeps its file name and page number from the moment it is read, so citations are exact and not guessed by the model.
- **Grounded themes.** Themes are built from every file (start, middle and end of long ones). The model may only name files that actually exist; any other name is dropped.
- **Keeps working when parts fail.** If embeddings are unavailable, it falls back to keyword search; if one Gemini model is down, it tries the next.

---

## 🗂️ Inside the repo

```
app.py        Streamlit app: upload, chat, themes
reader.py     PDF / Word / image / text → pages (OCR for scanned pages)
search.py     chunking, BM25 keyword search, rank fusion
ai.py         Gemini: embeddings, cited answers, themes
samples/      Budget speeches 2025-26 and 2026-27 (public, indiabudget.gov.in)
```

## 🚀 Run it locally

```bash
pip install -r requirements.txt     # plus Tesseract for OCR: apt install tesseract-ocr
streamlit run app.py
```

You'll need a free Gemini API key from [Google AI Studio](https://aistudio.google.com/).

---

## 📖 Story

DocuMind started as my AI-internship task for Wasserstoff (document Q&A with theme extraction). This is the rebuilt version: lighter stack (no LangChain or vector database to install), hybrid search, page-level citations, OCR for scanned PDFs, per-user privacy, and themes grounded in real file names.

<div align="center">

<br>

Made with ❤️ by **Aviral Meharishi**

[LinkedIn](https://www.linkedin.com/in/aviralmeharishi/) · [GitHub](https://github.com/aviralmeharishi) · aviralmeharishi@gmail.com

</div>
