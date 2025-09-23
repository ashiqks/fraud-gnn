# fraud-gnn

Integrate Neo4j GDS (PageRank, Louvain, FastRP) with PyTorch Geometric (GraphSAGE) for fraud detection on Elliptic.

## Layout
- scripts/cypher: Neo4j ingestion, projection, features, export
- data/: CSV exports from Neo4j
- src/fraud_gnn: Python package with data loaders and later utilities
- models/, train scripts to be added in later steps

## Setup
- Create venv and install requirements:
  - python -m venv .venv
  - .venv\\Scripts\\activate (Windows)
  - pip install -r requirements.txt

## Notes
- PyG install depends on your CUDA/CPU. See https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

### Using the loader
```python
from fraud_gnn import load_neo4j_csv
data, node_ids = load_neo4j_csv("data/transactions_features.csv", "data/edges.csv")
```

## Dataset
- Recommended: Elliptic Bitcoin Transactions dataset (Kaggle). It provides
  - `elliptic_txs_classes.csv` (labels per transaction)
  - `elliptic_txs_features.csv` (includes `time_step`)
  - `elliptic_txs_edgelist.csv` (directed edges between transactions)

### Download
1. Download from Kaggle (search "Elliptic Data Set").
2. Extract the three CSVs.
3. Copy them into your Neo4j DB Import folder (Neo4j Desktop → DB → … → Open Folder → Import).

### Ingest to Neo4j
- Use the Cypher in `scripts/cypher/01_import_elliptic.cypher` inside Neo4j Browser.
  - It creates `:Transaction` nodes with `tx_id`, `class_raw`, `label`, `time_step` and `:TX_TO` relationships.

### Feature generation
- Run `scripts/cypher/02_gds_projection.cypher` then `03_gds_features.cypher` to compute PageRank, Louvain, and FastRP.

### Export
- Run `scripts/cypher/04_export_tables.cypher` to create `transactions_features.csv` and `edges.csv` in the DB Import folder.

## End-to-end pipeline
1) Neo4j Desktop
   - Enable GDS + APOC plugins.
   - Move APOC settings to `apoc.conf` (Neo4j 5):
     - apoc.export.file.enabled=true
     - apoc.import.file.enabled=true
   - Keep in `neo4j.conf`:
     - dbms.security.procedures.unrestricted=gds.*,apoc.*
     - dbms.security.procedures.allowlist=gds.*,apoc.*
     - server.directories.import=import
2) Import Elliptic CSVs → run `01_import_elliptic.cypher`.
3) Project + compute features → run `02_gds_projection.cypher`, `03_gds_features.cypher` (uses write()).
4) Export tables → run `04_export_tables.cypher` (creates `transactions_features.csv`, `edges.csv`).
5) Train GraphSAGE
   - python train_graphsage.py --nodes data/transactions_features.csv --edges data/edges.csv --epochs 50
6) Evaluate
   - python eval_graphsage.py --nodes data/transactions_features.csv --edges data/edges.csv --ckpt checkpoints/graphsage.pt
7) Write back to Neo4j
   - python scripts/writeback_predictions.py --password <neo4j_password>

## Helper scripts
- scripts/cypher/01_import_elliptic.cypher
- scripts/cypher/02_gds_projection.cypher
- scripts/cypher/03_gds_features.cypher
- scripts/cypher/04_export_tables.cypher
- scripts/writeback_predictions.py

## Target task
- We start with node-level classification on `:Transaction` nodes.
  - Labels: `label=1` illicit, `label=0` licit, `label=-1` unknown (ignored for supervised loss).
  - Features: GDS `pagerank`, `community`, and `fastRP` embeddings; `time_step` available for temporal splits.
  - Temporal split suggestion: train on early `time_step`, validate on middle, test on later steps to reduce leakage.
