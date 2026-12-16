"""
Mini knowledge graph over drug-analog results (NetworkX).

Nodes : Lead, Analog, Target, and category nodes (hERG level, Synthesis class)
Edges : Lead -GENERATED-> Analog, Lead -TARGETS-> Target,
        Analog -HERG_RISK-> level, Analog -SYNTHESIS-> class

Input CSV columns (export these from your DRUG_IDEATION notebook):
  lead, target, analog_smiles, qed, sa_score, herg_score (0-3), passes_filters (True/False)
Optional: potency_est

Usage:
  python molecule_kg.py --csv analogs.csv
  python molecule_kg.py --demo        # fake placeholder data, to test the code only
"""
import argparse
import networkx as nx
import pandas as pd

HERG = {0: "LOW", 1: "LOW", 2: "MODERATE", 3: "HIGH"}   # same bands as your README

def synth_class(sa):
    return "Easy" if sa < 4 else "Moderate" if sa < 6 else "Complex"

def build_graph(df):
    g = nx.MultiDiGraph()
    for r in df.itertuples():
        g.add_node(r.lead, kind="Lead")
        g.add_node(r.target, kind="Target")
        if not g.has_edge(r.lead, r.target):
            g.add_edge(r.lead, r.target, rel="TARGETS")
        a = r.analog_smiles
        g.add_node(a, kind="Analog", qed=float(r.qed), sa=float(r.sa_score),
                   passes=bool(r.passes_filters),
                   potency=getattr(r, "potency_est", None))
        g.add_edge(r.lead, a, rel="GENERATED")
        herg, syn = "hERG_" + HERG[int(r.herg_score)], "SA_" + synth_class(r.sa_score)
        for c in (herg, syn):
            g.add_node(c, kind="Category")
        g.add_edge(a, herg, rel="HERG_RISK")
        g.add_edge(a, syn, rel="SYNTHESIS")
    return g

# ---- multi-hop queries ------------------------------------------------------
def analogs_for_target(g, target, herg="hERG_LOW", syn="SA_Easy", top=5):
    """Target <- Lead -> Analog -> (hERG, SA): 3 hops, all constraints at once."""
    out = []
    for lead in g.predecessors(target):
        for a in g.successors(lead):
            if g.nodes[a]["kind"] != "Analog":
                continue
            nbrs = set(g.successors(a))
            if herg in nbrs and syn in nbrs and g.nodes[a]["passes"]:
                out.append((g.nodes[a]["qed"], a, lead))
    return sorted(out, reverse=True)[:top]

def leads_sharing_target(g):
    """Lead -> Target <- Lead: which leads hit the same target?"""
    res = {}
    for t, d in g.nodes(data=True):
        if d["kind"] == "Target":
            leads = sorted(g.predecessors(t))
            if len(leads) > 1:
                res[t] = leads
    return res

def explain_path(g, analog, target):
    """Traceable evidence: the exact chain of facts linking an analog to a target."""
    for lead in g.predecessors(analog):
        if g.has_edge(lead, target):
            return [f"{lead} -TARGETS-> {target}", f"{lead} -GENERATED-> {analog}"]
    return []

def draw(g, path="kg.png", max_analogs=12):
    import matplotlib.pyplot as plt
    keep = [n for n, d in g.nodes(data=True) if d["kind"] != "Analog"]
    analogs = [n for n, d in g.nodes(data=True) if d["kind"] == "Analog"][:max_analogs]
    h = g.subgraph(keep + analogs)
    color = {"Lead": "#4C78A8", "Target": "#F58518", "Analog": "#54A24B", "Category": "#B279A2"}
    pos = nx.spring_layout(h, seed=1, k=0.9)
    plt.figure(figsize=(11, 8))
    nx.draw_networkx(h, pos, node_color=[color[h.nodes[n]["kind"]] for n in h],
                     labels={n: (n if len(n) < 16 else n[:6] + "…") for n in h},
                     font_size=7, node_size=420, arrows=True)
    plt.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()

def demo_df():
    import random
    random.seed(0)
    rows = []
    for lead, tgt in [("LeadA", "Target1"), ("LeadB", "Target1"), ("LeadC", "Target2")]:
        for i in range(10):
            rows.append(dict(lead=lead, target=tgt, analog_smiles=f"DEMO_{lead}_{i}",
                             qed=round(random.uniform(.6, .95), 3),
                             sa_score=round(random.uniform(1.8, 6.5), 2),
                             herg_score=random.randint(0, 3),
                             passes_filters=random.random() > .15))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--target")
    a = ap.parse_args()
    df = demo_df() if a.demo else pd.read_csv(a.csv)
    g = build_graph(df)
    print(f"Graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")

    shared = leads_sharing_target(g)
    print("\nQ1. Leads sharing a target:", shared or "none")

    tgt = a.target or (next(iter(shared)) if shared else df.target.iloc[0])
    print(f"\nQ2. Top analogs for {tgt} with LOW hERG, Easy synthesis, passing filters:")
    hits = analogs_for_target(g, tgt)
    for qed, an, lead in hits:
        print(f"  QED {qed:.3f}  {an}  (from {lead})")
    if hits:
        print("\nQ3. Evidence path for the best hit:")
        for step in explain_path(g, hits[0][1], tgt):
            print("  ", step)
    draw(g)
    print("\nSaved kg.png")