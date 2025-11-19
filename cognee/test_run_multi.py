import asyncio
import os
from dotenv import load_dotenv
import cognee
import networkx as nx
import matplotlib.pyplot as plt
import json

load_dotenv()

paragraphs = """
GetBICName
Returns the name of specified BIC or empty string, if the BIC is invalid. This function uses the BankDirectoryPlus or the BIC+IBAN directory or BIC directory whichever is available. If the directory is not available it returns null.
Syntax

GetBICName(String str1)

Category

Swift
Usage

The following formula code returns the name of BIC IRVTUS3NSTC.

def nameValue= GetBICName ("IRVTUS3NSTC");
GetBICInfo
Returns the BIC Info object (or null) for the given BIC. This function uses the BankDirectoryPlus or the BIC+IBAN directory or BIC directory whichever is available. If the directory is not available it returns null.

Syntax
GetBICInfo(String BIC);

Category
Swift

 

Usage

This is used for validation purpose (Internal use only)
GetIBAN
Returns IBAN based on given country code and BBAN. If invalid name is given then this function returns empty string.

 

Syntax

GetIBAN(String str1,String str2)

Category
Swift
Usage

The following formula code returns true.

GetIBAN("BE", "510-0075470-61")=="BE62510007547061"

GetPaperIBAN
Returns paper form of the given ElectronicIBAN.

 
Syntax

GetPaperIBAN(String str1)

Category
Swift

Usage
The following formula code returns true.

GetPaperIBAN("BE62510007547061")=="BE62 5100 0754 7061"

DeriveBICFromIBAN
Returns BICPlusIBAN record for the given IBAN. The purpose is to derive the BIC from the IBAN. This can be useful in situations where the IBAN is present but the BIC is missing in a SEPA payment instruction. This function requires BICPlusIBAN resource in the runtime. If the directory is not available it returns null.

Logic

The following logic is implemented:

 

1.     Data extract

a.     From the IBAN to check, retrieve the country code (1st two characters of the IBAN)

b.     In the IS file, find the record with the corresponding IBAN COUNTRY CODE

c.     Use the fields BANK IDENTIFIER POSITION and IBAN NATIONAL ID LENGTH to find the start position and the length of the data to extract within the IBAN.

d.     Apply these parameters to the IBAN to extract the IBAN NATIONAL ID.

 

2.     Look-up

a.     In the BI file, look up the row by using in the search key the IBAN COUNTRY CODE and the UNIQUE IBAN NATIONAL ID containing values from the previous step.

b.     In the retrieved record the BIC CODE and the BRANCH CODE provide the BIC of the account servicing      institution. The IBAN BIC CODE and the IBAN BRANCH CODE provide the BIC to be used together with the IBAN. For institutions not connected to SWIFT, the ROUTING BIC CODE and the ROUTING BRANCH CODE provide the BIC to be used for message routing purposes.

This function uses the BIC+IBAN directory for validation. If the directory is not available it returns empty string.


Syntax

DeriveBICFromIBAN(IBAN) 

Category
Swift

Usage

The following formula code returns true.

DeriveBICFromIBAN ("DE32533800424510002321")
"""


async def fetch_simplified_graph():
    """Return simplified nodes and edges and an id->label map.

    nodes: list of {id, label, props}
    edges: list of {source, target, relation, props}
    id_to_label: mapping of node id -> human readable label
    """
    # Use the package-level helper so retrieval is consistent across callers
    result = await cognee.get_simplified_graph(filter_text_chunks=False)

    # result has keys: nodes, edges, id_to_label
    simple_nodes = result.get("nodes", [])
    simple_edges = result.get("edges", [])
    id_to_label = result.get("id_to_label", {})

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
    print("🔹 Clearing previous data...")
    # Clean all system data including graph, vector, and metadata
    await cognee.prune.prune_system(graph=True, vector=True, metadata=True, cache=True)
    await cognee.prune.prune_data()
    
    print("🔹 Adding multiple texts to Cognee...")
    # for p in paragraphs:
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

    H = nx.DiGraph()
    for n in graph_nodes:
        nid = n["id"]
        label = n.get("label") or nid
        props = n.get("props", {}) or {}
        H.add_node(nid, label=label, **props)

    for e in graph_edges:
        src = e["source"]
        tgt = e["target"]
        rel = e.get("relation")
        props = e.get("props", {}) or {}
        H.add_edge(src, tgt, relationship=rel, **props)

    # Visualize the simplified graph
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(H)
    nx.draw_networkx_nodes(H, pos, node_color="lightblue")
    nx.draw_networkx_edges(H, pos, edge_color="gray")
    nx.draw_networkx_labels(
        H,
        pos,
        labels={n: d.get("label", n) for n, d in H.nodes(data=True)},
        font_size=9,
    )
    plt.title("Cognee Knowledge Graph (simplified)", fontsize=16)
    # Use non-blocking mode for plot display
    # plt.show(block=False)
    plt.show()
    
    # Keep the plot window open while the rest of the code executes
    # plt.ion()  # Turn on interactive mode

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
        await save_graph_json("graph_simplified_full.json")
        with open("graph_simplified_filtered.json", "w", encoding="utf-8") as f:
            json.dump({"nodes": filtered_nodes, "edges": filtered_edges}, f, default=str, indent=2)
        print("🔹 Saved simplified graph exports: graph_simplified_full.json, graph_simplified_filtered.json")
    except Exception as ex:
        print(f"⚠️ Could not produce simplified export: {ex}")

    # Run multiple queries against the knowledge graph
    queries = [
        "What will volpay generate?",
        "What is the Fedwire payment process flow?",
        "What are the components of the Business Application Header?",
        "What format is the Creation Date in?",
        "What happens after successful generation of FEDISO Pacs.008?"
    ]

    print("\n🔹 Running multiple queries...")
    for query in queries:
        print(f"\n📝 Query: '{query}'")
        results = await cognee.search(query)
        print("✅ Results:")
        for r in results:
            print(f"  • {r}")

async def run_queries(queries=None):
    """Run multiple queries against the existing knowledge graph."""
    if queries is None:
        # queries = [
        #     "What will volpay generate?",
        #     "What is the Fedwire payment process flow?",
        #     "What are the components of the Business Application Header?",
        #     "What format is the Creation Date in?",
        #     "What happens after successful generation of FEDISO Pacs.008?"
        # ]
        queries = [
            "What are the difference between GetIBAN and GetPaperIBAN?",
            "How to use GetBICName function?",
            "What is the syntax for DeriveBICFromIBAN?",
            "how to get BIC from IBAN?"
        ]

    print("\n🔹 Running queries against existing knowledge graph...")
    for query in queries:
        print(f"\n📝 Query: '{query}'")
        results = await cognee.search(query)
        print("✅ Results:")
        for r in results:
            print(f"  • {r}")

if __name__ == "__main__":
    # # To rebuild the full graph and run queries:
    # asyncio.run(main())
    
    # To just run queries against existing graph without rebuilding:
    asyncio.run(run_queries())
    
    # # To run specific queries:
    # custom_queries = [
    #     "What are the components of Pacs.008?",
    #     "What is the role of SWITCH in this process?"
    # ]
    # asyncio.run(run_queries(custom_queries))
