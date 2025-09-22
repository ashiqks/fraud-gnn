// Step 3: Export nodes and edges with features to CSV (APOC)
// Files will be created in the DB's import folder

// Export transactions with features and label; embedding is JSON string
CALL apoc.export.csv.query(
  "MATCH (t:Transaction)\n RETURN t.tx_id AS id,\n        t.label AS label,\n        t.time_step AS time_step,\n        t.pagerank AS pagerank,\n        t.community AS community,\n        apoc.convert.toJson(t.fastRP) AS embedding",
  "transactions_features.csv",
  {}
);

// Export edges (transactions graph)
CALL apoc.export.csv.query(
  "MATCH (a:Transaction)-[:TX_TO]->(b:Transaction)\n RETURN a.tx_id AS src, b.tx_id AS dst",
  "edges.csv",
  {}
);

// Optional: verify counts by loading the generated CSVs
CALL apoc.load.csv('file:///transactions_features.csv') YIELD map
RETURN count(map) AS transactions_features_rows;

CALL apoc.load.csv('file:///edges.csv') YIELD map
RETURN count(map) AS edges_rows;
