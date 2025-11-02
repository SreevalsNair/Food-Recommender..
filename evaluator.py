import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from recommender import recommend_foods

nutrients = [
    'Water', 'Energy (Atwater General Factors)', 'Protein',
    'Total lipid (fat)', 'Carbohydrate, by difference', 'Ash',
    'Calcium, Ca', 'Iron, Fe', 'Magnesium, Mg'
]

def compute_top_k_precision(recommend_fn, df, test_queries, k=3):
    hits = 0
    for query, rule in test_queries:
        results, explanation, debug = recommend_fn(query, df)
        top_items = results[:k]
        if any(is_correct_static(df, item, rule) for item in top_items):
            hits += 1
    return hits / len(test_queries)

def compute_mrr(recommend_fn, df, test_queries, k=5):
    rr_sum = 0
    for query, rule in test_queries:
        results, explanation, debug = recommend_fn(query, df)
        found_rank = 0
        for i, item in enumerate(results[:k], start=1):
            if is_correct_static(df, item, rule):
                found_rank = i
                break
        if found_rank > 0:
            rr_sum += 1 / found_rank
    return rr_sum / len(test_queries)

def test_similarity_consistency(recommend_fn, df, sample_n=10):
    import random
    base_foods = random.sample(list(df["Food"]), sample_n)
    model_scores = []
    random_scores = []
    for food in base_foods:
        query = f"similar to {food}"
        results, _, _ = recommend_fn(query, df)
        top_items = results[:3]
        base_row = df[df["Food"] == food].iloc[0]
        base_vec = base_row[nutrients].values.astype(float)
        for item in top_items:
            item_row = df[df["Food"] == item["Food"]].iloc[0]
            vec = item_row[nutrients].values.astype(float)
            sim = cosine_similarity([base_vec], [vec])[0][0]
            model_scores.append(sim)
        random_foods = random.sample(list(df["Food"]), 3)
        for f in random_foods:
            rand_row = df[df["Food"] == f].iloc[0]
            vec = rand_row[nutrients].values.astype(float)
            sim = cosine_similarity([base_vec], [vec])[0][0]
            random_scores.append(sim)
    return np.mean(model_scores), np.mean(random_scores)

def is_correct_static(df, item, rule):
    row = df[df["Food"] == item["Food"]].iloc[0]
    protein_mean = df["Protein"].mean()
    fat_mean = df["Total lipid (fat)"].mean()
    carb_mean = df["Carbohydrate, by difference"].mean()
    energy_mean = df["Energy (Atwater General Factors)"].mean()
    iron_mean = df["Iron, Fe"].mean()

    if rule == "protein_high":
        return row["Protein"] >= protein_mean
    if rule == "fat_low":
        return row["Total lipid (fat)"] <= fat_mean
    if rule == "carb_low":
        return row["Carbohydrate, by difference"] <= carb_mean
    if rule == "energy_low":
        return row["Energy (Atwater General Factors)"] <= energy_mean
    if rule == "iron_high":
        return row["Iron, Fe"] >= iron_mean
    if rule == "similar_category":
        return True
    return False

def compute_ndcg(recommend_fn, df, test_queries, k=5):
    import numpy as np
    ndcg_scores = []
    for query, rule in test_queries:
        results, _, _ = recommend_fn(query, df)
        relevance = [1 if is_correct_static(df, item, rule) else 0 for item in results[:k]]
        dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(relevance))
        idcg = sum(sorted(relevance, reverse=True)[i] / np.log2(i + 2) for i in range(len(relevance)))
        ndcg_scores.append(dcg / idcg if idcg > 0 else 0)
    return np.mean(ndcg_scores)

def constraint_satisfaction_rate(recommend_fn, df, test_queries, k=3):
    satisfied = 0
    for query, rule in test_queries:
        results, _, _ = recommend_fn(query, df)
        top_items = results[:k]
        if all(is_correct_static(df, item, rule) for item in top_items):
            satisfied += 1
    return satisfied / len(test_queries)

def category_purity(recommend_fn, df, k=5):
    purities = []
    for food in df["Food"].sample(min(20, len(df))):
        query = f"similar to {food}"
        base_cat = df[df["Food"] == food]["Food Category"].iloc[0]
        results, _, _ = recommend_fn(query, df)
        top_items = results[:k]
        same_cat = sum(1 for item in top_items if df[df["Food"] == item["Food"]]["Food Category"].iloc[0] == base_cat)
        purities.append(same_cat / k)
    return np.mean(purities)


df = pd.read_csv("processed_nutrition.csv")
test_queries = [
    ("high in protein", "protein_high"),
    ("foods low in fat", "fat_low"),
    ("similar to chicken", "similar_category"),
    ("similar to apple", "similar_category"),
    ("high iron foods", "iron_high"),
    ("low carb foods", "carb_low"),
    ("high protein dairy", "protein_high"),
    ("low fat fruits", "fat_low"),
    ("foods similar to yogurt", "similar_category"),
    ("low calorie foods", "energy_low")
]

print("Top3 Precision:", compute_top_k_precision(recommend_foods, df, test_queries, k=3))
print("MRR:", compute_mrr(recommend_foods, df, test_queries, k=5))
print("SimConsistency:", test_similarity_consistency(recommend_foods, df))
print("NDCG@5:", compute_ndcg(recommend_foods, df, test_queries, k=5))
print("ConstraintSR:", constraint_satisfaction_rate(recommend_foods, df, test_queries, k=3))
print("Category Purity:", category_purity(recommend_foods, df, k=5))