// Step 2B: Compute features on 'fraudGraph'
CALL gds.pageRank.mutate('fraudGraph', { mutateProperty: 'pagerank', maxIterations: 20, dampingFactor: 0.85 })
YIELD nodePropertiesWritten, ranIterations;
CALL gds.louvain.mutate('fraudGraph', { mutateProperty: 'community' })
YIELD communityCount, modularity;
CALL gds.fastRP.mutate('fraudGraph', {
  mutateProperty: 'fastRP',
  embeddingDimension: 64,
  normalizationStrength: 0.5
}) YIELD nodePropertiesWritten;

// Peek
MATCH (t:Transaction) RETURN t.tx_id AS tx_id, t.pagerank AS pr, t.community AS com, t.fastRP AS emb LIMIT 5;
