import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import pairwise_distances
from base_utils import SIM_MAP, LEVEL_MAP, DEFAULT_SIM_FEATURES, W_COS, W_EUC, WEIGHT_MULTIPLIER, find_best_food_match
from parser import parse_query

def recommend_foods(query: str, df_input, top_k=3, sim_features=None, debug=False):
    if sim_features is None:
        sim_features = DEFAULT_SIM_FEATURES.copy()

    existing_sim_features = [f for f in sim_features if f in df_input.columns]
    if not existing_sim_features:
        raise ValueError("No scaled features available in df for similarity. Make sure to run preprocessing to create *_scaled columns.")

    df_food_names = df_input['Food'].astype(str).tolist()
    df_categories = df_input['Food Category'].dropna().unique().tolist()
    similar_to_raw, category, conditions, mentioned_nutrients = parse_query(query, df_food_names, df_categories)

    if debug:
        print("PARSE -> similar_to:", similar_to_raw, "category:", category, "conditions:", conditions, "mentioned_nutrients:", mentioned_nutrients)

    candidates = df_input.copy()

    if category:
        candidates = candidates[candidates['Food Category'].astype(str).str.lower().str.contains(category.lower(), na=False)]

    for nk, lvl in conditions.items():
        lvl_col = LEVEL_MAP.get(nk)
        if lvl_col in candidates.columns:
            candidates = candidates[candidates[lvl_col] == lvl]

    if len(candidates) == 0:
        candidates = df_input.copy()
        for nk, lvl in conditions.items():
            lvl_col = LEVEL_MAP.get(nk)
            if lvl_col in candidates.columns:
                candidates = candidates[candidates[lvl_col] == lvl]

    if len(candidates) == 0:
        candidates = df_input.copy()
        if category:
            candidates = candidates[candidates['Food Category'].astype(str).str.lower().str.contains(category.lower(), na=False)]

    if len(candidates) == 0:
        candidates = df_input.copy()

    base_food_name = None
    if similar_to_raw:
        base_food_name = find_best_food_match(similar_to_raw, df_food_names)
        if base_food_name is None:
            base_food_name = find_best_food_match(similar_to_raw, df_food_names, cutoff=0.5)

    if base_food_name:
        candidates_no_base = candidates[candidates['Food'] != base_food_name].copy()
        if candidates_no_base.empty:
            return [], f"No other foods found similar to {base_food_name}.", {}

        feat_cols = [f for f in existing_sim_features if f in candidates_no_base.columns]
        base_vec = df_input.loc[df_input['Food'] == base_food_name, feat_cols].values.reshape(1, -1)
        cand_vecs = candidates_no_base[feat_cols].values

        weights = np.ones(len(feat_cols), dtype=float)
        for i, feat in enumerate(feat_cols):
            found_k = None
            for k, v in SIM_MAP.items():
                if v == feat:
                    found_k = k
                    break
            if found_k and found_k in mentioned_nutrients:
                weights[i] = WEIGHT_MULTIPLIER

        weighted_base = base_vec * weights
        weighted_cands = cand_vecs * weights

        cos_sims = cosine_similarity(weighted_cands, weighted_base).reshape(-1)
        euclid_dists = pairwise_distances(weighted_cands, weighted_base, metric='euclidean').reshape(-1)
        if np.ptp(euclid_dists) == 0:
            norm_euc = np.ones_like(euclid_dists) * 0.0
        else:
            norm_euc = (euclid_dists - euclid_dists.min()) / (euclid_dists.max() - euclid_dists.min())
        euc_sims = 1.0 - norm_euc
        combined = W_COS * cos_sims + W_EUC * euc_sims

        candidates_no_base = candidates_no_base.copy()
        candidates_no_base['_cos_sim'] = cos_sims
        candidates_no_base['_euc_sim'] = euc_sims
        candidates_no_base['_score'] = combined

        if 'protein' in conditions and conditions['protein'] == 'High':
            candidates_no_base = candidates_no_base.sort_values(by=['_score', 'Protein'], ascending=[False, False])
        else:
            candidates_no_base = candidates_no_base.sort_values(by='_score', ascending=False)

        top = candidates_no_base.head(top_k)
        expl_parts = []
        expl_parts.append(f"Similar to '{base_food_name}'")
        if conditions:
            expl_parts.append("with " + " and ".join([f"{k}={v}" for k, v in conditions.items()]))
        explanation = "; ".join(expl_parts)

        results = []
        for _, r in top.iterrows():
            results.append({
                'Food': r['Food'],
                'Protein': r.get('Protein', None),
                'Energy': r.get('Energy (Atwater General Factors)', None),
                'Score': r['_score'],
                'cos_sim': r['_cos_sim'],
                'euc_sim': r['_euc_sim']
            })

        diagnostics = {'start_count': len(df_input), 'after_filters': len(candidates), 'base_food_found': base_food_name, 'final_candidates': len(candidates_no_base)}
        return results, explanation, diagnostics
    else:
        rank_col = 'Protein'
        if conditions:
            first_nutrient = next(iter(conditions.keys()))
            rank_col_map = {
                'protein': 'Protein',
                'fat': 'Total lipid (fat)',
                'carb': 'Carbohydrate, by difference',
                'carbs': 'Carbohydrate, by difference',
                'energy': 'Energy (Atwater General Factors)',
                'water': 'Water'
            }
            rank_col = rank_col_map.get(first_nutrient, 'Protein')

        if conditions:
            first_nutrient = next(iter(conditions.keys()))
            ascending = True if conditions[first_nutrient] == 'Low' else False
        else:
            ascending = False

        candidates_sorted = candidates.sort_values(by=rank_col, ascending=ascending)
        top = candidates_sorted.head(top_k)

        results = []
        for _, r in top.iterrows():
            results.append({
                'Food': r['Food'],
                'Protein': r.get('Protein', None),
                'Energy': r.get('Energy (Atwater General Factors)', None)
            })

        explanation = ""
        if conditions:
            explanation = "Filtered by " + ", ".join([f"{k}={v}" for k, v in conditions.items()])
        elif category:
            explanation = f"Category: {category}"
        else:
            explanation = f"Top by {rank_col}"

        diagnostics = {'start_count': len(df_input), 'after_filters': len(candidates), 'base_food_found': None, 'final_candidates': len(candidates_sorted)}
        return results, explanation, diagnostics
