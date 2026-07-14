"""Phase A2 — build a knowledge graph of LCA concepts from the Phase A chunks.

Offline pipeline that turns the narrative textbook chunks (data/processed/
chunks.jsonl) into a NetworkX graph of entities and relationships, used online
by phase_b_query.graph_store to augment vector retrieval (hybrid GraphRAG).
"""
