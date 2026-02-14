# BFSI AI Assistant

A lightweight local AI assistant for answering Banking, Financial Services, and Insurance (BFSI) queries using a tiered architecture:

* Dataset matching (Tier 1)
* Fine-tuned Small Language Model (Tier 2)
* RAG retrieval from knowledge base (Tier 3)

---

## Features

* Runs locally (TinyLlama)
* Semantic search over curated dataset
* FAISS-based knowledge retrieval
* Guardrails for safe responses
* Interactive CLI mode

---

## Project Structure

```
bfsi-ai-assistant/
│
├── data/                  # BFSI dataset (JSON)
├── knowledge_base/        # Text documents for RAG
├── models/                # Fine-tuned LoRA adapters
├── src/                   # Source code
│   ├── orchestrator.py
│   ├── slm_handler.py
│   ├── rag_retriever.py
│   └── dataset_matcher.py
│
├── config.yaml            # Configuration file
└── requirements.txt
```

---

## Setup

### 1. Create Virtual Environment

```
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```
pip install -r requirements.txt
```

---

## Running the Assistant

Start interactive mode:

```
python src/orchestrator.py
```

Then type queries like:

```
What is EMI?
How is EMI calculated?
Is online banking safe?
```

Type `quit` to exit.

---

## Knowledge Base

Place text files inside:

```
knowledge_base/
```

Example:

```
emi_guide.txt
loan_policies.txt
```

These files are automatically indexed at startup.

---

## Configuration

Edit settings in:

```
config.yaml
```

You can change:

* Model temperature
* Retrieval threshold
* Chunk size
* Dataset path

---

## Notes

* Runs fully offline after models are downloaded.
* Dataset answers are prioritized for accuracy and compliance.
* RAG is used for complex financial explanations.

---

## License

For educational and demonstration purposes.
