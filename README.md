<div align="center">

# 🌉 SETU - Bridge to Knowledge

### Cross Lingual Information Retrieval & Multilingual RAG

**Curiosity has no language.**

Ask in your own language. Retrieve relevant Hindi passages. Get an evidence grounded answer in your language.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=for-the-badge)

![Languages](https://img.shields.io/badge/Languages-5-brightgreen?style=flat-square)
![Corpus](https://img.shields.io/badge/Hindi%20passages-5%2C00%2C000-brightgreen?style=flat-square)
![Retrievers](https://img.shields.io/badge/Retrievers-7-brightgreen?style=flat-square)
![nDCG Gain](https://img.shields.io/badge/Mean%20nDCG%4010-%2B11.9%25-brightgreen?style=flat-square)

</div>

---

## 📖 About the Project

A large amount of useful information is available in languages that users may not understand. Conventional keyword based search often struggles when the query and document are written in different scripts or languages.

**SETU** addresses this problem by combining multilingual semantic retrieval, cross encoder reranking and retrieval augmented generation (RAG). It searches a collection of **500,000 Hindi passages** using questions in five languages, retrieves relevant evidence and generates an answer in the user's language with passage level citations.

## 🌐 Supported Languages

| Language | Example query |
| :--- | :--- |
| Hindi — हिन्दी | नियमित व्यायाम के क्या फायदे हैं? |
| English | Why is sleep important for our health? |
| Gujarati — ગુજરાતી | સૂર્ય ઊર્જા કેવી રીતે કામ કરે છે? |
| Bengali — বাংলা | পানি সংরক্ষণ কেন গুরুত্বপূর্ণ? |
| Kannada — ಕನ್ನಡ | ಸೌರ ಶಕ್ತಿ ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ? |

Hindi to Hindi is **monolingual retrieval**, the other four languages use **cross lingual retrieval** over the same Hindi collection. Selected examples also demonstrate Romanized Gujarati and code mixed queries.

## 🖥️ Website Preview

### 1. Landing Page

<div align="center">
    <img src="https://drive.google.com/thumbnail?id=1LPn3WbCuzYZL7uYrlC3QJSSuXcCd3C79&amp;sz=w1600" alt="SETU landing page with multilingual question suggestions, speech input and language selector" width="100%" />
  <br />
  <sub>Multilingual question suggestions, voice input, language selection and a minimal chat interface.</sub>
</div>

### 2. Query & Answer Page

<div align="center">
    <img src="https://drive.google.com/thumbnail?id=1wn-F-guV0gCo6qcRmyMYid1eQYKebBQM&amp;sz=w1600" alt="SETU answering a Gujarati question about Wi-Fi and Bluetooth with original Hindi evidence and retrieval scores" width="100%" />
  <br />
  <sub>A Gujarati answer grounded in Hindi evidence, with clickable passage IDs and retrieval/reranking scores.</sub>
</div>

## ✨ Key Features

- 🔎 **Cross lingual semantic search:** multilingual queries search a common Hindi corpus without requiring translation into Hindi first.
- 🧠 **Neural reranking:** BGE cross encoder refines the ordering of the strongest retrieval candidates.
- 💬 **Multilingual RAG:** generates answers in the user's language using retrieved Hindi passages.
- 📑 **Transparent evidence:** shows original passages, IDs, dense similarity scores and reranking scores.
- 🛡️ **Evidence aware abstention:** prompts the generator to acknowledge insufficient evidence rather than invent an answer, citation IDs are audited.
- 🔄 **Conversational context:** uses recent chat history to resolve short follow up questions.
- 🎙️ **Voice input:** browser speech recognition with a selectable spoken language and editable transcript.
- 🔤 **Flexible query forms:** selected Romanized and code mixed inputs are demonstrated.

## 🏗️ System Architecture
   
```mermaid
flowchart TD
    A[User query] --> C[BGE-M3 multilingual query encoder]
    C --> D[Qdrant vector search]
    H[(500k Hindi passages and BGE-M3 vectors)] --> D
    D --> E[BGE cross-encoder reranking]
    E --> F[Top 5 Hindi evidence passages]
    F --> G[Hosted LLM with evidence grounded prompt]
    G --> I[Citation ID validation]
    I --> J[Answer in user language and evidence panel]
    F --> J
```

The final live pipeline uses BGE-M3 dense retrieval + Qdrant + BGE reranker v2-m3 + multilingual RAG. The benchmark uses exact dense search with FAISS, the website uses the Qdrant collection. The offline experiments compare reranking of the top 24 candidates, while the answer interface exposes five evidence passages.

## 🗂️ Dataset & Evaluation Protocol

| Component | Details |
| :--- | :--- |
| Source corpus | [IndicMARCO Hindi](https://huggingface.co/datasets/saifulhaq9/indicmarco), approximately 8.84 million passages |
| Experimental pool | 5,00,000 passages shared by all retrievers |
| Pool construction | Judged passages, Hindi BM25 top-1000 candidates and random distractors |
| Development set | TREC DL 2019 - 43 topics per language |
| Held-out test set | TREC DL 2020 - 54 topics per language |
| Query coverage | 97 unique topics × 5 language versions |
| Relevance judgments | Official TREC graded qrels (0–3), binary relevance threshold ≥ 2 |
| Metrics | nDCG@10, MRR@10, MAP@100, Recall@100 |

## 🧪 Retrieval Models & Experiments

| ID | Retriever | Type |
| :--- | :--- | :--- |
| S0 | BM25 (Pyserini / Lucene) | Lexical baseline |
| S1 | multilingual-E5-small | Dense |
| S2 | multilingual-E5-base | Dense |
| S3 | multilingual-E5-large | Dense |
| **S4** | **BGE-M3 dense** | **Selected first stage retriever** |
| S5 | BGE-M3 sparse | Learned sparse retrieval |
| S7 | Qwen3-Embedding-0.6B | Dense |

Additional experiments investigate Reciprocal Rank Fusion (RRF), cross encoder reranking and four LoRA fine tuning variants of E5-base (hard negatives, graded labels, Margin MSE distillation and query form augmentation). FAISS FlatIP, HNSW and IVFPQ are compared for the accuracy, latency and memory trade off.

## 📊 Experimental Results

### Held out TREC DL20 - nDCG@10

| Retrieval system | Hindi | English | Gujarati | Bengali | Kannada |
| :--- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.2879 | 0.0200 | 0.0000 | 0.0000 | 0.0000 |
| E5-small | 0.4742 | 0.4309 | 0.2848 | 0.3654 | 0.3301 |
| E5-base | 0.5031 | 0.4277 | 0.2989 | 0.3727 | 0.3353 |
| E5-large | 0.5550 | 0.4769 | 0.3960 | 0.4740 | 0.4596 |
| BGE-M3 sparse | 0.3461 | 0.0504 | 0.0000 | 0.0000 | 0.0000 |
| Qwen3-Embedding | 0.4204 | 0.5105 | 0.2510 | 0.3167 | 0.2110 |
| Five-dense RRF | 0.5383 | 0.6048 | 0.4542 | 0.4730 | 0.4497 |
| BGE-M3 dense | 0.5340 | 0.6059 | 0.4854 | 0.5001 | 0.4711 |
| **BGE-M3 + cross-encoder** | **0.5861** | **0.6600** | **0.5553** | **0.5726** | **0.5320** |

Reranking improves ranking quality in every evaluated language, with statistically significant DL20 gains after Holm correction. Recall@100 remains unchanged because reranking reorders existing candidates. Fine tuning improves E5 base in some languages, but the full pool fine tuned model does not outperform BGE-M3.

### 📈 Impact of Cross Encoder Reranking

```mermaid
xychart-beta
    title "Improvement from Cross-Encoder Reranking (TREC DL20)"
    x-axis ["Hindi", "English", "Gujarati", "Bengali", "Kannada"]
    y-axis "Δ nDCG@10" 0 --> 0.08
    bar [0.0521, 0.0541, 0.0699, 0.0725, 0.0609]
```

- **Bars:** BGE-M3 Dense Retrieval
- **Line:** BGE-M3 + Cross Encoder Reranking

🚀 Reranking improves mean nDCG@10 from **0.5193** to **0.5812**, achieving an **11.9% relative improvement**.

### Index & Latency Findings

| Index (ablation subset) | Recall@10 vs exact | Median search latency | Index size |
| :--- | ---: | ---: | ---: |
| FAISS FlatIP | 100% | 16.84 ms | 156.25 MB |
| HNSW | 98.67% | 0.87 ms | 166.63 MB |
| IVFPQ | 37.00% | 0.23 ms | 2.42 MB |

The saved Qdrant latency experiment reports approximately **114 ms** for dense retrieval and **781 ms** for retrieval with reranking. HNSW provides a strong accuracy speed trade off in the index ablation.

### 🔬 Qualitative Evaluation

The supplied result contains 13 cases covering English and Indic language retrieval, insufficient evidence responses, reformulation, Romanized Gujarati, code mixed technical questions, conversational follow ups and multi part explanations. You can view the complete collection of examples in the [PDF](./Results.pdf).



## 📚 Research Comparison

| Related work | Selected comparison |
| :--- | :--- |
| Hindi BEIR - NAACL 2025 | English to Hindi CC News best published nDCG@10 0.3500 vs SETU DL20 English 0.6600 |
| IndicIRSuite - ACL 2024 | Indic ColBERT MRR@10 0.219-0.232 vs SETU + CE 0.6622-0.7284 across four Indic languages |
| SqCLIR - FIRE 2025 | Hindi text nDCG@10: published BM25 0.2024 vs SETU + CE 0.6086 (combined DL19/DL20) |

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| Experiment environment | Python, PyTorch |
| Embedding & reranking | Hugging Face Transformers, Sentence Transformers, FlagEmbedding |
| Lexical & vector search | Pyserini, Lucene, FAISS, Qdrant |
| Fine tuning | PEFT / LoRA |
| Evaluation | NumPy, pandas, SciPy, IR metrics, Matplotlib |
| Web backend | FastAPI, Uvicorn |
| Web frontend | HTML, CSS, JavaScript, browser speech recognition |
| Answer Generation from Retrieved Documents | Hosted Gemini, Groq or OpenRouter providers |
| Demo access | Available via a public ngrok tunnel while the Colab session is active |

## 📁 Project Structure

```text
CLIR_Project/
├── Notebooks/
│   ├── Model_Training.ipynb
│   └── Retrieval_Pipeline_RAG_Website_demo.ipynb
├── clir_core/
│   ├── artifacts.py
│   ├── clir_ft_phase.py
│   ├── config.py
│   ├── encoder.py
│   ├── full_qdrant.py
│   ├── metrics.py
│   ├── query_recovery.py
│   ├── rag.py
│   ├── restore_multilingual.py
│   ├── vector_db.py
│   └── notebook_steps/
│       └── ...               # Evaluation, reranking, robustness and launch stages
├── web/
│   ├── api.py
│   └── static/
│       ├── app.js
│       ├── index.html
│       └── styles.css
├── Results.pdf
└── README.md
```

Large datasets, saved vectors, runs, adapters, metrics and the Qdrant snapshot are managed separately in the notebook's Google Drive project directory (`clir-hindi/artifacts/`). They are not bundled in the source code ZIP. You can access these files through the [Google Drive Project Folder](https://drive.google.com/drive/folders/1PUr9VFKebxXqMPUqm1wy3SLQHSaubfNm?usp=sharing) 

## 🚀 Getting Started

The supported workflow is **Google Colab with a GPU runtime**. The notebooks contain the environment installation and execution steps.

### 1. Obtain the project

Download and extract the final source archive from the [project Drive folder](https://drive.google.com/drive/folders/1PUr9VFKebxXqMPUqm1wy3SLQHSaubfNm?usp=sharing).

### 2. Build the retrieval artifacts (or restore the saved artifacts)

Open `Notebooks/Model_Training.ipynb` in Colab, select a GPU runtime, and execute the setup and experiment cells. The notebook installs OpenJDK 21 for Pyserini and the required Python libraries, mounts Drive and saves the corpus pool, embeddings, indexes and runs under:

```text
/content/drive/MyDrive/clir-hindi/
```

If using precomputed artifacts, place them in the same project directory or adjust `PROJECT_ROOT` in the demo notebook. A full rebuild is compute intensive.

### 3. Configure answer generation

Add at least one supported generation API key to Colab Secrets (or the server environment). 

| Secret | Purpose |
| :--- | :--- |
| `GEMINI_API_KEY` | Gemini generation provider |
| `GROQ_API_KEY` | Groq generation provider |
| `OPENROUTER_API_KEY` | OpenRouter generation provider |
| `NGROK_AUTHTOKEN` | Optional public tunnel for the Colab hosted website |

Without a generation key, the service can expose retrieved Hindi evidence, but cannot produce the hosted LLM answer.

### 4. Launch SETU

Open `Notebooks/Retrieval_Pipeline_RAG_Website_demo.ipynb` in Colab. Run the Drive configuration and environment setup, verify saved data/vectors and run the Qdrant restoration and website launch sections.

Default settings use the full 500k pool and require the saved Qdrant collection. If the collection is missing, restore the snapshot or enable the notebook's `BUILD_QDRANT_IF_MISSING` option with the required artifacts available.

The launch cell starts FastAPI on port `8000`, checks `/api/health`, and prints the ngrok URL when configured. The public link is temporary and works only while the notebook runtime and tunnel remain active.

### 🔌 API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| GET | `/` | SETU web interface |
| GET | `/api/health` | Collection readiness, active system and generation configuration |
| POST | `/api/chat` | Retrieve evidence and generate a multilingual response |

Example (run on the server runtime, or replace the base URL with the active tunnel):

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Why is sleep important for our health?","history":[]}'
```

---

<div align="center">

### 🌉 SETU - सेतु

**Connecting languages. Connecting knowledge.**

</div>