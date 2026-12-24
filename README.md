# SciFact RAG

A scientific claim verification experiment using MiniLM embeddings, FAISS
retrieval, and Llama 3.2 3B via Ollama. The verifier retrieves five papers
per claim and assesses sentences from their original abstracts.

## Results

The pilot runs use the same 30 balanced development claims. The full run
uses all 300 SciFact development claims.

| Method | Evaluation | Claims | Accuracy | Macro F1 | Sentence coverage |
|---|---|---:|---:|---:|---:|
| Baseline | Matched pilot | 30 | 33.33% | 0.3333 | |
| V1 | Matched pilot | 30 | 46.67% | 0.4568 | |
| V2 | Matched pilot | 30 | 36.67% | 0.2931 | 65.13% |
| V2.1 | Matched pilot | 30 | 36.67% | 0.2315 | 100% |
| V2.1 | Full development split | 300 | 36.33% | 0.1872 | 100% |

V1 scored highest on the matched pilot. In the full run, V2.1 labeled all
14,459 retrieved sentences and predicted NOT_ENOUGH_INFO for 293 of 300
claims. Sentence coverage measures how many sentences received a label.

[Aggregate metrics and confusion matrices](reports/results_summary.json)

## Reproduce on Windows

Install Python 3.13 and Ollama. Start Ollama before running the evaluation.

```powershell
py -3.13 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
ollama pull llama3.2:3b

& $py -m src.ingestion.load_dataset
$dataset = 'data/raw/scifact_verification'
New-Item -ItemType Directory -Force $dataset | Out-Null
Invoke-WebRequest -Uri 'https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz' -OutFile "$dataset/data.tar.gz"
tar -xzf "$dataset/data.tar.gz" -C $dataset

& $py -m src.preprocessing.clean_corpus
& $py -m src.preprocessing.create_chunks
& $py -m src.embeddings.generate_embeddings
& $py -m src.retrieval.build_index
& $py -m pytest -q
& $py -u -m src.evaluation.run_full_verification --method v2_1
```

Data sources include [SciFact](https://github.com/allenai/scifact) and
[BeIR SciFact](https://huggingface.co/datasets/BeIR/scifact).
