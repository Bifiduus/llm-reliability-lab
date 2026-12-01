# LLM Reliability Lab

A Python-based framework for evaluating the reliability of Retrieval-Augmented Generation (RAG) systems.

The project investigates how different document retrieval strategies influence the quality and reliability of LLM-generated answers.

It implements and compares four retrieval approaches:

- **BM25** – traditional keyword-based retrieval.
- **Dense Retrieval** – semantic search using sentence embeddings.
- **Hybrid Retrieval** – combination of lexical and semantic search using Reciprocal Rank Fusion (RRF).
- **Reranking** – refinement of retrieved results using a Cross-Encoder.

The retrieved documents are then provided as context to a locally hosted Large Language Model (Qwen 2.5 3B via Ollama), which generates answers based on the available information.

The objective is to build a reproducible evaluation pipeline and study the impact of retrieval strategies on answer quality, factual consistency and the ability to abstain when information is insufficient.

## Implemented Features

- PDF ingestion and text chunking.
- Four retrieval strategies: BM25, Dense, Hybrid and Reranking.
- Retrieval evaluation using Recall@k, MRR@k and nDCG@k.
- Local answer generation using Ollama and Qwen 2.5 3B.
- Benchmark containing 15 questions, including unanswerable questions.
- Separate retrieval and generation stages to reduce peak memory consumption.
- Incremental result saving and automatic resumption after interrupted generation.

## Tech Stack

| Component             | Technology                |
|-----------------------|---------------------------|
| Language              | Python                    |
| Keyword Retrieval     | BM25                      |
| Semantic Retrieval    | Sentence Transformers     |
| Reranking             | Cross-Encoder             |
| LLM Inference         | Ollama                    |
| Language Model        | Qwen 2.5 3B               |
| Evaluation            | Recall@k, MRR@k, nDCG@k   |
| Data Format           | JSON                      |


## Preliminary results

Initial retrieval results on a 15-question benchmark. The evaluation of the generation stage is still in progress.

<p align="center">
  <img src="data/images/recall_comparison.png" alt="Recall@k comparison" width="32%">
  <img src="data/images/mrr_comparison.png" alt="MRR@k comparison" width="32%">
  <img src="data/images/ndcg_comparison.png" alt="nDCG@k comparison" width="32%">
</p>

Apart from Dense retrieval, the other three methods perform comparably, with a slight lead for Reranking and BM25 on MRR@k and nDCG@k. Hybrid retrieval shows strong Recall@k. No single method clearly outperforms the others on this benchmark.


## Roadmap

- Evaluate answer quality and factual consistency of the generation stage
- Measure how the model handles unanswerable questions
- Extend the benchmark beyond 15 questions


## Installation

LLM Reliability Lab can be set up automatically on Linux or Ubuntu/WSL.

### Prerequisites

- Python 3.10+
- Git
- curl
- Python venv support (`python3-venv`)
- Sufficient RAM and disk space for the local models
- Internet connection

### Automatic setup

Clone the repository:

```bash
git clone https://github.com/Bifiduus/llm-reliability-lab.git
cd llm-reliability-lab
```

Run the installation script:

```bash
bash scripts/setup.sh
```

The setup script automatically:

1. Creates a Python virtual environment.
2. Installs the Python dependencies.
3. Downloads the scientific document corpus from arXiv.
4. Generates the document chunks.
5. Downloads the embedding and reranking models.
6. Installs Ollama if necessary and downloads Qwen2.5 3B.

### Running the project

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run the unit tests:

```bash
pytest -v
```

Evaluate the retrieval methods:

```bash
python src/evaluate_retrieval.py
```

Retrieve the most relevant chunks for each benchmark question using the different retrieval methods:

```bash
python src/retrieve_rag_contexts.py
```
The retrieved contexts are saved to results/retrieved_contexts.json.

Ollama must be running to evaluate the RAG pipelines. If necessary, start it with:

```bash
ollama serve
```
If the address is already in use, Ollama is likely already running.

Generate answers using the previously retrieved contexts:

```bash
python src/generate_rag_answers.py
```
The generated answers are saved incrementally to results/rag_results.json, allowing generation to resume after an interruption.

### Reproducibility

The benchmark questions are version-controlled, while the PDF corpus, generated chunks and experiment outputs are excluded from Git.

The setup script reconstructs the document corpus and downloads the required models.

Results can vary depending on model versions, hardware and generation settings.

## License

This project is licensed under the [MIT License](LICENSE).