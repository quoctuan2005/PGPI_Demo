import networkx as nx
import random
import matplotlib.pyplot as plt
from pyvis.network import Network
import time
import os

random.seed(42)

# =====================================================
# PGPI SOCIAL INFERENCE SYSTEM
# =====================================================

print("\n========================================")
print("PGPI SOCIAL INFERENCE SYSTEM")
print("========================================")

time.sleep(1)

# =====================================================
# STEP 1 — LOAD FACEBOOK GRAPH
# =====================================================

print("\n[1/8] Loading Facebook graph...")

G = nx.read_edgelist(
    "facebook_combined.txt",
    nodetype=int
)

time.sleep(1)

print(f"Loaded {G.number_of_nodes()} users")
print(f"Loaded {G.number_of_edges()} friendships")

# =====================================================
# STEP 2 — USER INPUT
# =====================================================

while True:

    try:

        target_user = int(
            input(
                "\nEnter target user ID (0-4038): "
            )
        )

        if target_user not in G.nodes():

            print("User does not exist.")
            continue

        break

    except:

        print("Invalid input.")

print(f"\nSelected User: {target_user}")

# =====================================================
# STEP 3 — BUILD PARTIAL GRAPH
# =====================================================

print("\n[2/8] Building Partial Social Graph...")

neighbors = list(
    G.neighbors(target_user)
)

# limit graph size
neighbors = neighbors[:30]

subgraph_nodes = (
    neighbors + [target_user]
)

SG = G.subgraph(
    subgraph_nodes
).copy()

time.sleep(1)

print(
    f"Partial graph contains "
    f"{SG.number_of_nodes()} users"
)

# =====================================================
# STEP 4 — GENERATE USER PROFILES
# =====================================================

print("\n[3/8] Generating user profiles...")

genders = [
    "Male",
    "Female"
]

interest_pool = [
    "AI",
    "Python",
    "Anime",
    "Gaming",
    "NBA",
    "Fashion",
    "Music",
    "DataScience",
    "Kpop",
    "Football",
    "MachineLearning",
    "Movies",
    "CyberSecurity",
    "Blockchain"
]

for node in SG.nodes():

    # -----------------------------------
    # generate interests first
    # -----------------------------------

    interests = random.sample(
        interest_pool,
        k=random.randint(2, 4)
    )

    SG.nodes[node]["interests"] = interests

    # -----------------------------------
    # interest-based gender scoring
    # -----------------------------------

    male_score = 0
    female_score = 0

    for interest in interests:

        # male-oriented interests
        if interest in [
            "Football",
            "NBA",
            "Gaming",
            "Blockchain",
            "CyberSecurity"
        ]:

            male_score += 1

        # female-oriented interests
        elif interest in [
            "Fashion",
            "Kpop",
            "Movies"
        ]:

            female_score += 1

        # neutral interests
        elif interest in [
            "AI",
            "Python",
            "DataScience",
            "MachineLearning"
        ]:

            male_score += 0.5
            female_score += 0.5

    # -----------------------------------
    # assign gender
    # -----------------------------------

    if male_score > female_score:

        gender = "Male"

    elif female_score > male_score:

        gender = "Female"

    else:

        gender = random.choice(
            genders
        )

    SG.nodes[node]["gender"] = gender

# =====================================================
# STEP 5 — HIDE TARGET ATTRIBUTE
# =====================================================

real_gender = SG.nodes[
    target_user
]["gender"]

SG.nodes[target_user][
    "gender"
] = "Unknown"

time.sleep(1)

print(
    "Target user's gender hidden"
)

# =====================================================
# STEP 6 — FACT PRIORITIZATION
# =====================================================

print("\n[4/8] Applying Fact Prioritization...")

fact_weights = {
    "AI": 1.0,
    "Python": 0.9,
    "MachineLearning": 1.0,
    "DataScience": 1.0,
    "CyberSecurity": 0.9,
    "Blockchain": 0.8,
    "Anime": 0.5,
    "Music": 0.2,
    "Football": 0.7,
    "NBA": 0.7,
    "Fashion": 0.8,
    "Gaming": 0.6,
    "Movies": 0.5,
    "Kpop": 0.7
}

time.sleep(1)

print("High-value facts prioritized")

# =====================================================
# STEP 7 — BUILD EXTENDED GRAPH
# =====================================================

print("\n[5/8] Building Extended Social Graph...")

EG = nx.Graph()

# add user nodes
for node in SG.nodes():

    EG.add_node(
        f"user_{node}",
        type="user"
    )

# add interest nodes
for node in SG.nodes():

    interests = SG.nodes[node][
        "interests"
    ]

    for interest in interests:

        EG.add_node(
            interest,
            type="interest"
        )

        EG.add_edge(
            f"user_{node}",
            interest
        )

time.sleep(1)

print(
    f"Extended graph contains "
    f"{EG.number_of_nodes()} nodes"
)

# =====================================================
# STEP 8 — SIMILARITY FUNCTIONS
# =====================================================

def weighted_interest_score(
    i1,
    i2
):

    common = i1 & i2

    score = 0

    for item in common:

        score += fact_weights.get(
            item,
            0.5
        )

    return score


def similarity(u, v):

    # --------------------------------
    # friendship similarity
    # --------------------------------

    n1 = set(
        SG.neighbors(u)
    )

    n2 = set(
        SG.neighbors(v)
    )

    friend_sim = 0

    if len(n1 | n2) > 0:

        friend_sim = (
            len(n1 & n2)
            /
            len(n1 | n2)
        )

    # --------------------------------
    # interest similarity
    # --------------------------------

    i1 = set(
        SG.nodes[u]["interests"]
    )

    i2 = set(
        SG.nodes[v]["interests"]
    )

    interest_score = (
        weighted_interest_score(
            i1,
            i2
        )
    )

    interest_score = (
        interest_score / 3
    )

    # --------------------------------
    # final similarity
    # --------------------------------

    final_score = (
        0.3 * friend_sim +
        0.7 * interest_score
    )

    return final_score

# =====================================================
# STEP 9 — RUN PGPI INFERENCE
# =====================================================

print("\n[6/8] Running PGPI inference...")

time.sleep(1)

scores = {}

neighbor_results = []

for neighbor in SG.neighbors(
    target_user
):

    gender = SG.nodes[neighbor][
        "gender"
    ]

    sim = similarity(
        target_user,
        neighbor
    )

    target_interests = set(
        SG.nodes[target_user][
            "interests"
        ]
    )

    neighbor_interests = set(
        SG.nodes[neighbor][
            "interests"
        ]
    )

    common = (
        target_interests &
        neighbor_interests
    )

    neighbor_results.append(
        (
            neighbor,
            sim,
            gender,
            common
        )
    )

    if gender not in scores:

        scores[gender] = 0

    scores[gender] += sim

# =====================================================
# STEP 10 — TOP SIMILAR USERS
# =====================================================

neighbor_results.sort(
    key=lambda x: x[1],
    reverse=True
)

print("\n========================================")
print("TOP SIMILAR USERS")
print("========================================")

for (
    neighbor,
    sim,
    gender,
    common
) in neighbor_results[:5]:

    print(
        f"\nUser {neighbor}"
    )

    print(
        f"Gender: {gender}"
    )

    print(
        f"Similarity: {sim:.2f}"
    )

    print(
        f"Common Interests: {list(common)}"
    )

# =====================================================
# STEP 11 — FINAL PREDICTION
# =====================================================

prediction = max(
    scores,
    key=scores.get
)

confidence = (
    scores[prediction]
    /
    sum(scores.values())
)

print("\n========================================")
print("PGPI RESULT")
print("========================================")

print(
    f"Predicted Gender: {prediction}"
)

print(
    f"Confidence Score: "
    f"{confidence:.2f}"
)

print(
    f"Actual Gender: "
    f"{real_gender}"
)

# =====================================================
# STEP 12 — VISUALIZE PARTIAL GRAPH
# =====================================================

print("\n[7/8] Visualizing Partial Graph...")

node_colors = []

for node in SG.nodes():

    gender = SG.nodes[node][
        "gender"
    ]

    if node == target_user:

        node_colors.append(
            "yellow"
        )

    elif gender == "Male":

        node_colors.append(
            "lightblue"
        )

    else:

        node_colors.append(
            "pink"
        )

plt.figure(figsize=(12, 8))

pos = nx.spring_layout(
    SG,
    seed=42
)

nx.draw(
    SG,
    pos,
    with_labels=True,
    node_color=node_colors,
    node_size=900,
    font_size=8
)

plt.title(
    "Partial Social Graph"
)

plt.savefig(
    "partial_graph.png"
)

plt.close()

# =====================================================
# STEP 13 — INTERACTIVE GRAPH
# =====================================================

print("\n[8/8] Building Interactive Graph...")

net = Network(
    height="750px",
    width="100%",
    bgcolor="#222222",
    font_color="white"
)

# add nodes
for node in EG.nodes(data=True):

    name = node[0]
    node_type = node[1]["type"]

    if node_type == "user":

        if name == f"user_{target_user}":

            color = "yellow"

        else:

            color = "skyblue"

        shape = "dot"
        size = 20

    else:

        color = "lightgreen"
        shape = "square"
        size = 15

    net.add_node(
        name,
        label=name,
        color=color,
        shape=shape,
        size=size
    )

# add edges
for edge in EG.edges():

    net.add_edge(
        edge[0],
        edge[1]
    )

# save html
output_file = "output_graph.html"

net.write_html(output_file)

# =====================================================
# FINISH
# =====================================================

print("\n========================================")
print("DEMO COMPLETE")
print("========================================")

print(
    f"\nInteractive graph saved as:"
)

print(
    os.path.abspath(output_file)
)

print(
    "\nOpen graph.html in your browser."
)