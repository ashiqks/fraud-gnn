// Elliptic dataset ingestion (Neo4j 5.x)
// Place CSVs in the DB import folder: elliptic_txs_classes.csv, elliptic_txs_features.csv, elliptic_txs_edgelist.csv
CREATE CONSTRAINT tx_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.tx_id IS UNIQUE;
CALL () {
  LOAD CSV WITH HEADERS FROM 'file:///elliptic_txs_classes.csv' AS row
  WITH coalesce(row.txId, row.txid, row.transactionId) AS txid, coalesce(row.class, row.label) AS cls
  WHERE txid IS NOT NULL
  MERGE (t:Transaction {tx_id: txid})
  SET t.class_raw = cls
} IN TRANSACTIONS OF 10000 ROWS;
MATCH (t:Transaction)
SET t.label = CASE t.class_raw WHEN '1' THEN 1 WHEN '2' THEN 0 ELSE NULL END;
CALL () {
  LOAD CSV WITH HEADERS FROM 'file:///elliptic_txs_features.csv' AS row
  WITH coalesce(row.txId, row.txid, row.transactionId) AS txid, coalesce(row.time_step, row.timeStep) AS ts
  WHERE txid IS NOT NULL AND ts IS NOT NULL
  MATCH (t:Transaction {tx_id: txid})
  SET t.time_step = toInteger(ts)
} IN TRANSACTIONS OF 10000 ROWS;
CALL () {
  LOAD CSV WITH HEADERS FROM 'file:///elliptic_txs_edgelist.csv' AS row
  WITH coalesce(row.txId_1, row.txId1, row.source, row.src) AS s, coalesce(row.txId_2, row.txId2, row.target, row.dst) AS d
  WHERE s IS NOT NULL AND d IS NOT NULL
  MATCH (src:Transaction {tx_id: s})
  MATCH (dst:Transaction {tx_id: d})
  MERGE (src)-[:TX_TO]->(dst)
} IN TRANSACTIONS OF 10000 ROWS;
