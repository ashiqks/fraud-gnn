// Step 2B: Compute and WRITE features on "fraudGraph" so they persist on nodes
CALL gds.pageRank.write('fraudGraph', { writeProperty: 'pagerank', maxIterations: 20, dampingFactor: 0.85 });
CALL gds.louvain.write('fraudGraph', { writeProperty: 'community' });
CALL gds.fastRP.write('fraudGraph', { writeProperty: 'fastRP', embeddingDimension: 64, normalizationStrength: 0.5 });
// Peek a few nodes
MATCH (t:Transaction)
RETURN t.tx_id AS tx_id, t.pagerank AS pr, t.community AS com, t.fastRP AS emb
LIMIT 5;
