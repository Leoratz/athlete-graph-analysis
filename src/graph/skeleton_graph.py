import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


# Définition des articulations (nœuds du graphe)
# Ordre COCO, le même que les points renvoyés par rtmlib (Body, to_openpose=False).
# "G" et "D" désignent la gauche et la droite de l'athlète, pas de l'image.

JOINTS = {
    0: "Nez",
    1: "Oeil_G",
    2: "Oeil_D",
    3: "Oreille_G",
    4: "Oreille_D",
    5: "Epaule_G",
    6: "Epaule_D",
    7: "Coude_G",
    8: "Coude_D",
    9: "Poignet_G",
    10: "Poignet_D",
    11: "Hanche_G",
    12: "Hanche_D",
    13: "Genou_G",
    14: "Genou_D",
    15: "Cheville_G",
    16: "Cheville_D",
}


# Connexions anatomiques (arêtes du graphe)

EDGES = [
    # Tête
    (0, 1),   # Nez → Oeil G
    (0, 2),   # Nez → Oeil D
    (1, 3),   # Oeil G → Oreille G
    (2, 4),   # Oeil D → Oreille D
    (3, 5),   # Oreille G → Epaule G
    (4, 6),   # Oreille D → Epaule D
    # Buste
    (5, 6),   # Epaule G → Epaule D
    (5, 11),  # Epaule G → Hanche G
    (6, 12),  # Epaule D → Hanche D
    (11, 12), # Hanche G → Hanche D
    # Bras
    (5, 7),   # Epaule G → Coude G
    (7, 9),   # Coude G → Poignet G
    (6, 8),   # Epaule D → Coude D
    (8, 10),  # Coude D → Poignet D
    # Jambes
    (11, 13), # Hanche G → Genou G
    (13, 15), # Genou G → Cheville G
    (12, 14), # Hanche D → Genou D
    (14, 16), # Genou D → Cheville D
]


# Articulations à risque (pour la course)

RISK_JOINTS = [11, 12, 13, 14]  # Hanches et genoux

def build_skeleton_graph():
    """Construit et retourne le graphe de squelette"""
    G = nx.Graph()

    for idx, name in JOINTS.items():
        is_risk = idx in RISK_JOINTS
        G.add_node(idx, name=name, risk=is_risk)

    G.add_edges_from(EDGES)

    return G

def graph_from_keypoints(keypoints, scores=None):
    """
    Construit le graphe d'une image à partir des points de rtmlib.
    keypoints : 17 points (x, y), ou (x, y, z) plus tard en 3D
    scores    : confiance de chaque point (optionnel)
    Chaque nœud reçoit sa position dans l'attribut "pos".
    """
    keypoints = np.asarray(keypoints, dtype=float)
    if keypoints.shape[0] != len(JOINTS):
        raise ValueError(
            f"{keypoints.shape[0]} points reçus, {len(JOINTS)} attendus (ordre COCO)"
        )

    G = build_skeleton_graph()
    for idx in G.nodes():
        G.nodes[idx]["pos"] = keypoints[idx]
        if scores is not None:
            G.nodes[idx]["score"] = float(scores[idx])
    return G

def visualize_graph(G):
    """Visualise le graphe avec couleurs par zone"""
    plt.figure(figsize=(10, 12))

    color_map = []
    for node in G.nodes():
        if node in [0, 1, 2, 3, 4]:
            color_map.append("#a78bfa")   # Tête - violet
        elif node in [5, 6]:
            color_map.append("#60a5fa")   # Buste - bleu
        elif node in [7, 8, 9, 10]:
            color_map.append("#34d399")   # Bras - vert
        elif node in [11, 12]:
            color_map.append("#f97316")   # Hanches - orange
        elif node in [13, 14]:
            color_map.append("#ef4444")   # Genoux - rouge (risque)
        else:
            color_map.append("#facc15")   # Chevilles - jaune

    pos = {
        0:  (0,    10),
        1:  (-0.3, 10.3),
        2:  (0.3,  10.3),
        3:  (-0.6, 10.1),
        4:  (0.6,  10.1),
        5:  (-1.5, 8),
        6:  (1.5,  8),
        7:  (-2,   6.5),
        8:  (2,    6.5),
        9:  (-2.2, 5),
        10: (2.2,  5),
        11: (-0.8, 6.5),
        12: (0.8,  6.5),
        13: (-0.8, 4),
        14: (0.8,  4),
        15: (-0.8, 2),
        16: (0.8,  2),
    }

    labels = {idx: name for idx, name in JOINTS.items()}

    nx.draw(G, pos=pos, labels=labels, node_color=color_map,
            node_size=800, font_size=7, font_color="white",
            edge_color="#555", width=2)

    plt.title("Graphe de squelette humain (ordre COCO) — BioGraph Sports\n🔴 Genoux (risque)  🟠 Hanches  🔵 Buste  🟢 Bras  🟣 Tête  🟡 Chevilles",
              fontsize=11)
    plt.tight_layout()
    plt.savefig("skeleton_graph.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Graphe sauvegardé : skeleton_graph.png")

if __name__ == "__main__":
    G = build_skeleton_graph()
    print(f"✅ Graphe créé : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")
    visualize_graph(G)
