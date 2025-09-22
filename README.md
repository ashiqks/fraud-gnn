# fraud-gnn

Integrate Neo4j GDS (PageRank, Louvain, FastRP) with PyTorch Geometric (GraphSAGE) for fraud detection on Elliptic.

## Layout
- scripts/cypher: Neo4j ingestion, projection, features, export
- data/: CSV exports from Neo4j
- models/, train scripts to be added in later steps

## Setup
- Create venv and install requirements:
  - python -m venv .venv
  - .venv\\Scripts\\activate (Windows)
  - pip install -r requirements.txt

## Notes
- PyG install depends on your CUDA/CPU. See https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
