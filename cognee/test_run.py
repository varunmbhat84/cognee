import asyncio
import os
from dotenv import load_dotenv
import cognee
import networkx as nx
import matplotlib.pyplot as plt
import json
import typing

load_dotenv()

# paragraphs = [
#     "Albert Einstein developed the theory of relativity.",
#     "Isaac Newton discovered the laws of motion and gravity.",
#     "Marie Curie conducted pioneering research on radioactivity.",
#     "Nikola Tesla invented alternating current electrical systems.",
#     "Charles Darwin proposed the theory of evolution by natural selection.",
#     "Galileo Galilei improved the telescope and made astronomical discoveries.",
#     "Alan Turing is considered the father of computer science.",
#     "Rosalind Franklin contributed to the discovery of DNA structure.",
#     "Ada Lovelace is known as the first computer programmer.",
#     "Stephen Hawking studied black holes and theoretical physics."
# ]
paragraphs = """
SEGMENT 1:
On 2023-07-12 the Apollo Microgrid project in Portsville installed battery banks to stabilise local renewable supply.
Engineers observed voltage drift during evening peak hours after initial commissioning, traced to inverter firmware v2.0 timing mismatch.

SEGMENT 2:
Dr. Laila Mendes, lead systems integrator, recommended rolling back to inverter firmware v1.8 for devices installed before 2022,
but proposed a parametric patch that would synchronize real-time clocks without a full rollback.

SEGMENT 3:
The procurement record shows vendor SOLTRON delivered 120 inverters and specified a warranty that excludes firmware-induced grid instability.
An internal ticket (#4559) flagged five inverters with abnormal telemetry and overlapping serial numbers in batch B-13.

SEGMENT 4:
A customer complaint on 2023-07-20 reported flicker and equipment trips in Block-C, coinciding with a scheduled load-shedding event.
Field technician Suresh restored operations by replacing a noisy contactor and resetting the inverter network, documenting steps.

SEGMENT 5:
The control algorithm uses a consensus-based sync protocol: each inverter exchanges heartbeat messages every 250 ms,
but latencies above 400 ms lead to desync; telemetry shows occasional 500–700 ms bursts during storms.

SEGMENT 6:
A maintenance log notes that on 2023-06-30 a substation transformer was overloaded due to an unexpected harmonic resonance,
which increased thermal stress; the team reconfigured filter banks and shifted reactive compensation to phase B.

SEGMENT 7:
Cost analysis: downtime from trips averages \$4,200 per hour for Portsville microgrid; extended outages pushed insurance claims,
and finance required a root-cause report before approving firmware upgrades beyond warranty terms.

SEGMENT 8:
An earlier lab study (2021) showed that tighter clock synchronization reduces desync events by 78% when combined with adaptive heartbeat intervals,
but required firmware-level timestamping and an authenticated NTP source to avoid security spoofing.

"""

async def get_simplified_graph_with_relations(filter_text_chunks: bool = True) -> typing.Dict[str, typing.Any]:
    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()

    id_to_label: typing.Dict[str, str] = {}
    simple_nodes: typing.List[typing.Dict[str, typing.Any]] = []

    for node_id, props in nodes:
        label = None
        if isinstance(props, dict):
            label = props.get("name") or props.get("label") or props.get("title")
        label = label or str(node_id)
        id_to_label[str(node_id)] = label
        simple_nodes.append({
            "id": str(node_id),
            "label": label,
            "props": props or {}
        })

    simple_edges: typing.List[typing.Dict[str, typing.Any]] = []
    for e in edges:
        try:
            src, tgt, rel, props = e
        except Exception:
            src, tgt, rel = e[0], e[1], e[2]
            props = e[3] if len(e) > 3 else {}
        simple_edges.append({
            "source": str(src),
            "target": str(tgt),
            "relation": rel,
            "props": props or {}
        })

    if filter_text_chunks:
        text_node_ids = {
            n["id"]
            for n in simple_nodes
            if (n.get("label") or "").startswith("text_")
            or "text" in (n.get("props") or {})
        }
        filtered_nodes = [
            n for n in simple_nodes if n["id"] not in text_node_ids
        ]
        filtered_edges = [
            e for e in simple_edges
            if e["source"] not in text_node_ids and e["target"] not in text_node_ids
        ]
    else:
        filtered_nodes = simple_nodes
        filtered_edges = simple_edges

    return {"nodes": filtered_nodes, "edges": filtered_edges, "id_to_label": id_to_label}


async def visualize_cognee_graph():
    graph_data = await get_simplified_graph_with_relations()
    nodes = graph_data["nodes"]
    edges = graph_data["edges"]

    G = nx.DiGraph()

    # Add nodes
    for node in nodes:
        G.add_node(node["id"], label=node["label"])

    # Add edges with relation labels
    for edge in edges:
        src = edge["source"]
        tgt = edge["target"]
        rel = edge.get("relation", "")
        G.add_edge(src, tgt, label=rel)

    pos = nx.spring_layout(G, k=0.5, iterations=50)

    plt.figure(figsize=(12, 8))
    nx.draw_networkx_nodes(G, pos, node_color="skyblue", node_size=1000, alpha=0.8)
    nx.draw_networkx_labels(G, pos, labels={n["id"]: n["label"] for n in nodes}, font_size=8)

    # Draw edges and relation labels
    nx.draw_networkx_edges(G, pos, arrowstyle="->", arrowsize=10, edge_color="gray", width=1.5)
    edge_labels = {(u, v): d["label"] for u, v, d in G.edges(data=True) if d.get("label")}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7, label_pos=0.5)

    plt.title("Cognee Knowledge Graph (with Relations)", fontsize=14)
    plt.axis("off")
    plt.show()

async def fetch_simplified_graph():
    """Return simplified nodes and edges and an id->label map.

    nodes: list of {id, label, props}
    edges: list of {source, target, relation, props}
    id_to_label: mapping of node id -> human readable label
    """
    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()

    id_to_label = {}
    simple_nodes = []
    for node_id, props in nodes:
        label = None
        if isinstance(props, dict):
            label = props.get("name") or props.get("label") or props.get("title")
        label = label or str(node_id)
        id_to_label[str(node_id)] = label
        simple_nodes.append({"id": str(node_id), "label": label, "props": props or {}})

    simple_edges = []
    for e in edges:
        try:
            src, tgt, rel, props = e
        except Exception:
            src, tgt, rel = e[0], e[1], e[2]
            props = e[3] if len(e) > 3 else {}
        simple_edges.append({"source": str(src), "target": str(tgt), "relation": rel, "props": props or {}})

    return simple_nodes, simple_edges, id_to_label


async def print_relations(limit=200):
    """Print a limited number of human-readable relations."""
    simple_nodes, simple_edges, id_to_label = await fetch_simplified_graph()
    for i, edge in enumerate(simple_edges):
        if i >= limit:
            break
        s = id_to_label.get(edge["source"], edge["source"])
        t = id_to_label.get(edge["target"], edge["target"])
        print(f"{s} --[{edge['relation']}]--> {t}")


async def save_graph_json(path="graph.json"):
    """Save simplified graph to JSON file."""
    simple_nodes, simple_edges, _ = await fetch_simplified_graph()
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"nodes": simple_nodes, "edges": simple_edges}, f, default=str, indent=2)


def filter_out_text_chunks(simple_nodes, simple_edges):
    """Remove nodes that look like text chunk nodes (e.g., label starts with 'text_' or contain raw text)."""
    text_node_ids = {n["id"] for n in simple_nodes if (n["label"] or "").startswith("text_") or "text" in (n["props"] or {})}
    filtered_nodes = [n for n in simple_nodes if n["id"] not in text_node_ids]
    filtered_edges = [e for e in simple_edges if e["source"] not in text_node_ids and e["target"] not in text_node_ids]
    return filtered_nodes, filtered_edges

async def main():
    print("🔹 Adding multiple texts to Cognee...")
    # for p in paragraphs:
    await cognee.prune.prune_system(graph=True, vector=True, metadata=True, cache=True)
    await cognee.prune.prune_data()
    
    await cognee.add(paragraphs)

    print("🔹 Building knowledge graph...")
    # cognify persists the extracted graph to the configured graph database.
    # It does not return the graph object. Call without unsupported kwargs.
    await cognee.cognify()

    # Retrieve the persisted graph from the configured graph engine and convert to networkx
    from cognee.infrastructure.databases.graph import get_graph_engine

    graph_engine = await get_graph_engine()
    nodes, edges = await graph_engine.get_graph_data()

    if not nodes and not edges:
        print("⚠️ No graph data found in the configured graph engine.")
        return

    # --- Build and visualize a simplified graph (human-readable labels) ---
    # The original visualization included all internal nodes and UUIDs (text chunks,
    # internal metadata). We'll build a compact graph from the simplified export
    # that filters out chunk/text nodes and uses readable labels.

    simple_nodes, simple_edges, id_to_label = await fetch_simplified_graph()
    filtered_nodes, filtered_edges = filter_out_text_chunks(simple_nodes, simple_edges)

    if not filtered_nodes and not filtered_edges:
        print("⚠️ No filtered graph data found; falling back to full graph visualization.")
        # Fall back to minimal visualization of the full simplified graph
        graph_nodes = simple_nodes
        graph_edges = simple_edges
    else:
        graph_nodes = filtered_nodes
        graph_edges = filtered_edges

    # H = nx.DiGraph()
    # for n in graph_nodes:
    #     nid = n["id"]
    #     label = n.get("label") or nid
    #     props = n.get("props", {}) or {}
    #     H.add_node(nid, label=label, **props)

    # for e in graph_edges:
    #     src = e["source"]
    #     tgt = e["target"]
    #     rel = e.get("relation")
    #     props = e.get("props", {}) or {}
    #     H.add_edge(src, tgt, relationship=rel, **props)

    # # Visualize the simplified graph
    # plt.figure(figsize=(12, 8))
    # pos = nx.spring_layout(H)
    # nx.draw_networkx_nodes(H, pos, node_color="lightblue")
    # nx.draw_networkx_edges(H, pos, edge_color="gray")
    # nx.draw_networkx_labels(
    #     H,
    #     pos,
    #     labels={n: d.get("label", n) for n, d in H.nodes(data=True)},
    #     font_size=9,
    # )
    # plt.title("Cognee Knowledge Graph (simplified)", fontsize=16)
    # plt.show()

    # --- Use helper functions to produce a simplified export and print relations ---
    try:
        print("🔹 Generating simplified graph export...")
        # `simple_nodes`, `simple_edges`, `id_to_label`, `filtered_nodes`, and
        # `filtered_edges` were created above when building the simplified plot.

        # Print first 50 relations (human-readable)
        for i, e in enumerate((filtered_edges or [])[:50]):
            s = id_to_label.get(e["source"], e["source"]) if id_to_label else e["source"]
            t = id_to_label.get(e["target"], e["target"]) if id_to_label else e["target"]
            print(f"{s} --[{e['relation']}]--> {t}")

        # Save simplified full graph (including text nodes) and filtered graph
        await save_graph_json("graph_complex_data.json")
        with open("graph_complex_data.json", "w", encoding="utf-8") as f:
            json.dump({"nodes": filtered_nodes, "edges": filtered_edges}, f, default=str, indent=2)
        print("🔹 Saved simplified graph exports: graph_complex_data.json, graph_complex_data.json")
    except Exception as ex:
        print(f"⚠️ Could not produce simplified export: {ex}")

    print("🔹 Searching...")
    query = "Explain the likely root cause(s) for the July 2023 Portsville twilight outages, describe the immediate field remediation steps taken, and propose a low-risk firmware strategy that complies with vendor warranty constraints and finance approval"
    results = await cognee.search(query)

    print(f"\n✅ Results for: '{query}'")
    for r in results:
        print(r)

async def run_queries(queries=None):
    """Run multiple queries against the existing knowledge graph."""
    if queries is None:
        queries = [
            "What will volpay generate?",
            "What is the Fedwire payment process flow?",
            "What are the components of the Business Application Header?",
            "What format is the Creation Date in?",
            "What happens after successful generation of FEDISO Pacs.008?"
        ]
        # queries = [
        #     "Explain the likely root cause(s) for the July 2023 Portsville twilight outages, describe the immediate field remediation steps taken, and propose a low-risk firmware strategy that complies with vendor warranty constraints and finance approval.",
        #     "Estimate the financial exposure if trips continue for 6 hours during peak season, and list the technical/practical steps (in order) to avoid such losses while ensuring security against time-spoofing"
        # ]

    print("\n🔹 Running queries against existing knowledge graph...")
    for query in queries:
        print(f"\n📝 Query: '{query}'")
        results = await cognee.search(query)
        print("✅ Results:")
        for r in results:
            print(f"  • {r}")
                
if __name__ == "__main__":
    asyncio.run(main())
    asyncio.run(visualize_cognee_graph())
    # To just run queries against existing graph without rebuilding:
    # asyncio.run(run_queries())
    
    # # To run specific queries:
    # custom_queries = [
    #     "What are the components of Pacs.008?",
    #     "What is the role of SWITCH in this process?"
    # ]
    # asyncio.run(run_queries(custom_queries))
