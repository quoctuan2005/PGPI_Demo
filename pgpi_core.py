import networkx as nx
import random
import os
from pyvis.network import Network

# =====================================================
# GLOBAL DATA INITIALIZATION
# =====================================================
random.seed(42)

# Global variables so we don't load the graph on every request
G = None
fact_weights = {
    "AI": 0.7,
    "Python": 0.7,
    "MachineLearning": 0.7,
    "Gundam": 1.0,
    "CyberSecurity": 0.7,
    "Blockchain": 0.8,
    "Anime": 0.5,
    "Music": 0.2,
    "Football": 0.7,
    "NBA": 0.7,
    "Fashion": 0.8,
    "Gaming": 0.6,
    "Movies": 0.5,
    "Kpop": 0.7,
    "Cosmetics": 0.8,
    "Yoga": 1.0,
    "Baking": 0.6,
    "Shopping": 0.5
}

interest_pool = list(fact_weights.keys())
genders = ["Male", "Female"]

def init_graph():
    global G
    if G is None:
        file_path = os.path.join(os.path.dirname(__file__), "facebook_combined.txt")
        G = nx.read_edgelist(file_path, nodetype=int)
        
        print("Pre-assigning user profiles...")
        
        male_pool = ["Football", "NBA", "Gaming", "Blockchain", "CyberSecurity", "Gundam"]
        female_pool = ["Fashion", "Kpop", "Cosmetics", "Yoga", "Baking", "Shopping"]
        neutral_pool = ["AI", "Python", "DataScience", "MachineLearning", "Movies", "Anime", "Music"]
        
        for node in G.nodes():
            gender = random.choice(genders)
            
            if gender == "Male":
                num_male = random.randint(2, 3)
                num_neutral = random.randint(0, 1)
                interests = random.sample(male_pool, k=num_male) + random.sample(neutral_pool, k=num_neutral)
                # 25% chance to have 1 female interest (cross-edge for natural look)
                if random.random() < 0.25:
                    interests += random.sample(female_pool, k=1)
            else:
                num_female = random.randint(2, 3)
                num_neutral = random.randint(0, 1)
                interests = random.sample(female_pool, k=num_female) + random.sample(neutral_pool, k=num_neutral)
                # 25% chance to have 1 male interest (cross-edge for natural look)
                if random.random() < 0.25:
                    interests += random.sample(male_pool, k=1)
                
            G.nodes[node]["gender"] = gender
            G.nodes[node]["interests"] = interests
    return G

def run_inference(target_user_str):
    global G
    init_graph()
    
    try:
        target_user = int(target_user_str)
    except ValueError:
        return {"error": "Invalid user ID"}
    
    if target_user not in G.nodes():
        return {"error": "User does not exist in graph"}
    
    # -------------------------------------------------
    # STEP 1: BUILD PARTIAL GRAPH (CRAWLING BUDGET)
    # -------------------------------------------------
    # Simulating limited data access/API rate limits in real social networks
    MAX_CRAWL_NODES = 30
    all_neighbors = list(G.neighbors(target_user))
    
    print(f"\n--- Crawl Budget Simulation ---")
    print(f"Crawl Budget: {MAX_CRAWL_NODES} nodes")
    print(f"Actual Neighbors: {len(all_neighbors)} nodes")
    
    neighbors = all_neighbors[:MAX_CRAWL_NODES]
    
    crawl_stats = {
        "budget": MAX_CRAWL_NODES,
        "actual": len(all_neighbors),
        "collected": len(neighbors),
        "usage": min(100, int((len(neighbors)/MAX_CRAWL_NODES)*100))
    }
    
    print(f"Collected: {crawl_stats['collected']} nodes")
    print(f"Budget usage: {crawl_stats['usage']}%\n")
    
    subgraph_nodes = neighbors + [target_user]
    SG = G.subgraph(subgraph_nodes).copy()
    
    # -------------------------------------------------
    # STEP 2: GET USER PROFILES & DYNAMIC FACT WEIGHTING
    # -------------------------------------------------
    # Attributes are now pre-assigned in init_graph() for consistency.
    real_gender = SG.nodes[target_user]["gender"]
    SG.nodes[target_user]["gender"] = "Unknown"
    
    def compute_dynamic_fact_weights(subgraph):
        m_count = 0
        f_count = 0
        interest_counts = {"Male": {}, "Female": {}}
        
        for node in subgraph.nodes():
            gender = subgraph.nodes[node].get("gender")
            if gender == "Unknown": continue
            if gender == "Male": m_count += 1
            if gender == "Female": f_count += 1
            
            for interest in subgraph.nodes[node].get("interests", []):
                if interest not in interest_counts[gender]:
                    interest_counts[gender][interest] = 0
                interest_counts[gender][interest] += 1
                
        dynamic_weights = {}
        all_interests = set(interest_counts["Male"].keys()) | set(interest_counts["Female"].keys())
        
        for interest in all_interests:
            m_ratio = interest_counts["Male"].get(interest, 0) / m_count if m_count > 0 else 0
            f_ratio = interest_counts["Female"].get(interest, 0) / f_count if f_count > 0 else 0
            # Weight = discrimination power (difference in ratios)
            weight = abs(m_ratio - f_ratio)
            dynamic_weights[interest] = round(weight + 0.01, 3) # Add small base weight
            
        print("--- Dynamic Fact Weights Computed (Fact Prioritization) ---")
        for k, v in sorted(dynamic_weights.items(), key=lambda x: x[1], reverse=True):
            print(f"{k} -> {v}")
        print()
        return dynamic_weights

    global fact_weights
    fact_weights = compute_dynamic_fact_weights(SG)

    # -------------------------------------------------
    # STEP 3: SIMILARITY FUNCTIONS (FIXED)
    # -------------------------------------------------
    def weighted_interest_score(i1, i2):
        common = i1 & i2
        union = i1 | i2
        score_intersection = sum([fact_weights.get(item, 0.5) for item in common])
        score_union = sum([fact_weights.get(item, 0.5) for item in union])
        return score_intersection / score_union if score_union > 0 else 0

    def similarity(u, v):
        # 1. Friendship similarity
        n1 = set(G.neighbors(u))
        n2 = set(G.neighbors(v))
        friend_sim = 0
        if len(n1 | n2) > 0:
            friend_sim = len(n1 & n2) / len(n1 | n2)
            
        # 2. Interest similarity
        i1 = set(SG.nodes[u]["interests"])
        i2 = set(SG.nodes[v]["interests"])
        interest_score = weighted_interest_score(i1, i2)
        
        # 3. Final similarity (configurable weights)
        final_score = 0.3 * friend_sim + 0.7 * interest_score
        return friend_sim, interest_score, final_score

    # -------------------------------------------------
    # STEP 4: RUN PGPI INFERENCE (ITERATIVE PROPAGATION)
    # -------------------------------------------------
    NUM_ITERATIONS = 5
    print("--- Starting Iterative Propagation Inference ---")
    
    # Initialize soft labels
    node_scores = {}
    for n in SG.nodes():
        g = SG.nodes[n]["gender"]
        if g == "Male": node_scores[n] = {"Male": 1.0, "Female": 0.0}
        elif g == "Female": node_scores[n] = {"Male": 0.0, "Female": 1.0}
        else: node_scores[n] = {"Male": 0.5, "Female": 0.5}
        
    iteration_logs = []
        
    for i in range(NUM_ITERATIONS):
        print(f"Iteration {i+1}/{NUM_ITERATIONS}")
        new_scores = {}
        for n in SG.nodes():
            if SG.nodes[n]["gender"] != "Unknown":
                new_scores[n] = node_scores[n]
                continue
                
            m_accum = 0
            f_accum = 0
            for neighbor in SG.neighbors(n):
                _, _, sim = similarity(n, neighbor)
                m_accum += sim * node_scores[neighbor]["Male"]
                f_accum += sim * node_scores[neighbor]["Female"]
                
            tot = m_accum + f_accum
            if tot > 0:
                new_scores[n] = {"Male": m_accum/tot, "Female": f_accum/tot}
            else:
                new_scores[n] = {"Male": 0.5, "Female": 0.5}
        node_scores = new_scores
        
        target_male = round(node_scores[target_user]["Male"], 3)
        target_female = round(node_scores[target_user]["Female"], 3)
        iteration_logs.append({
            "iteration": i + 1,
            "male_prob": target_male,
            "female_prob": target_female
        })

    print("\n--- Final Results Preparation ---")
    scores = {"Male": 0, "Female": 0}
    neighbor_results = []
    
    for neighbor in SG.neighbors(target_user):
        f_sim, i_sim, sim = similarity(target_user, neighbor)
        
        n_male_prob = node_scores[neighbor]["Male"]
        n_female_prob = node_scores[neighbor]["Female"]
        gender_label = "Male" if n_male_prob > n_female_prob else "Female"
        
        target_interests = set(SG.nodes[target_user]["interests"])
        neighbor_interests = set(SG.nodes[neighbor]["interests"])
        common = target_interests & neighbor_interests
        
        n1 = set(G.neighbors(target_user))
        n2 = set(G.neighbors(neighbor))
        common_friends = n1 & n2
        
        neighbor_results.append({
            "id": neighbor,
            "gender": gender_label,
            "common_friends": len(common_friends),
            "common_interests": list(common),
            "friend_sim": round(f_sim, 3),
            "interest_sim": round(i_sim, 3),
            "sim": round(sim, 3)
        })
        
        scores["Male"] += sim * n_male_prob
        scores["Female"] += sim * n_female_prob

    # Sort and pick top
    neighbor_results.sort(key=lambda x: x["sim"], reverse=True)
    top_similar = neighbor_results[:5]

    # Predict
    if scores:
        prediction = max(scores, key=scores.get)
        confidence = scores[prediction] / sum(scores.values()) if sum(scores.values()) > 0 else 0
    else:
        prediction = "Unknown"
        confidence = 0

    # -------------------------------------------------
    # STEP 5: VISUALIZE INTERACTIVE GRAPH
    # -------------------------------------------------
    EG = nx.Graph()
    # Add user nodes
    for node in SG.nodes():
        EG.add_node(f"user_{node}", type="user", gender=SG.nodes[node]["gender"])
        
    # Add interest nodes
    for node in SG.nodes():
        for interest in SG.nodes[node]["interests"]:
            EG.add_node(interest, type="interest")
            EG.add_edge(f"user_{node}", interest)
            
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="#1e293b", cdn_resources="remote")
    net.toggle_physics(True)
    
    for node in EG.nodes(data=True):
        name = node[0]
        node_type = node[1]["type"]
        
        if node_type == "user":
            if name == f"user_{target_user}":
                color = "#d4af37" # Classic Gold target
                size = 30
            else:
                color = "#1e3a8a" if node[1]["gender"] == "Male" else "#be123c"
                size = 20
            shape = "dot"
        else:
            color = "#0f766e" # Deep Teal interests
            shape = "square"
            size = 15
            
        net.add_node(name, label=name, color=color, shape=shape, size=size)
        
    for edge in EG.edges():
        net.add_edge(edge[0], edge[1])
        
    # Vercel Serverless environment only allows writing to /tmp
    graph_path = "/tmp/graph.html"
    net.write_html(graph_path)

    # Inject CSS to force full light background on the generated HTML page
    with open(graph_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    light_css = "<style>html, body { background-color: #ffffff !important; margin: 0; padding: 0; height: 100%; } #mynetwork { background-color: #ffffff !important; }</style>"
    html_content = html_content.replace("</head>", light_css + "</head>")
    
    # Remove the temp file
    if os.path.exists(graph_path):
        os.remove(graph_path)

    # Return structured result
    return {
        "success": True,
        "target_user": target_user,
        "real_gender": real_gender,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "top_similar": top_similar,
        "all_neighbors": neighbor_results,
        "total_scores": {k: round(v, 3) for k, v in scores.items()},
        "graph_html": html_content,
        "crawl_stats": crawl_stats,
        "dynamic_weights": fact_weights,
        "iteration_logs": iteration_logs
    }

if __name__ == "__main__":
    # Test
    print(run_inference("0"))
