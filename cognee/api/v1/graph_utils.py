import typing

from typing import List, Dict, Tuple


async def get_full_graph() -> Tuple[List[tuple], List[tuple]]:
    """Return the raw graph data from the configured graph engine.

    Returns:
        (nodes, edges)
        - nodes: list of tuples (node_id, properties)
        - edges: list of tuples (source_id, target_id, relation, properties?)

    This function simply forwards to the configured graph adapter's
    `get_graph_data()` call and returns the result unchanged.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()

    return nodes, edges


async def get_simplified_graph(filter_text_chunks: bool = True) -> Dict[str, typing.Any]:
    """Return a simplified, human-friendly representation of the graph.

    Args:
        filter_text_chunks: If True, remove likely text-chunk nodes (labels starting
            with "text_" or nodes with a `text` property). Set False to keep all nodes.

    Returns:
        {
            "nodes": [ {"id": str, "label": str, "props": dict}, ... ],
            "edges": [ {"source": str, "target": str, "relation": str, "props": dict}, ... ],
            "id_to_label": {id: label}
        }

    Note: This function is adapter-agnostic but expects the adapter to return
    nodes and edges in the shape used by `GraphDBInterface.get_graph_data()`.
    """
    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()

    id_to_label: Dict[str, str] = {}
    simple_nodes: List[Dict[str, typing.Any]] = []

    for node_id, props in nodes:
        label = None
        if isinstance(props, dict):
            # prefer common human-friendly fields
            label = props.get("name") or props.get("label") or props.get("title")
        label = label or str(node_id)
        id_to_label[str(node_id)] = label
        simple_nodes.append({"id": str(node_id), "label": label, "props": props or {}})

    simple_edges: List[Dict[str, typing.Any]] = []
    for e in edges:
        try:
            src, tgt, rel, props = e
        except Exception:
            # support shorter tuples
            src, tgt, rel = e[0], e[1], e[2]
            props = e[3] if len(e) > 3 else {}
        simple_edges.append({"source": str(src), "target": str(tgt), "relation": rel, "props": props or {}})

    if filter_text_chunks:
        text_node_ids = {n["id"] for n in simple_nodes if (n.get("label") or "").startswith("text_") or "text" in (n.get("props") or {})}
        filtered_nodes = [n for n in simple_nodes if n["id"] not in text_node_ids]
        filtered_edges = [e for e in simple_edges if e["source"] not in text_node_ids and e["target"] not in text_node_ids]
    else:
        filtered_nodes = simple_nodes
        filtered_edges = simple_edges

    return {"nodes": filtered_nodes, "edges": filtered_edges, "id_to_label": id_to_label}
