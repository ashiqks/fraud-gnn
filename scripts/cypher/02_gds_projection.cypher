// Step 2A: Drop existing projection (if any) and project graph
// Safe drop: if 'fraudGraph' does not exist, this query does nothing
CALL gds.graph.list('fraudGraph') YIELD graphName
CALL gds.graph.drop(graphName) YIELD graphName AS dropped
RETURN dropped;
// Project Transactions and TX_TO edges
CALL gds.graph.project(
  'fraudGraph',
  ['Transaction'],
  { TX_TO: { type: 'TX_TO', orientation: 'NATURAL' } }
);
// Inspect counts
CALL gds.graph.list('fraudGraph') YIELD nodeCount, relationshipCount RETURN nodeCount, relationshipCount;
