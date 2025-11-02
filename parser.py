import re
from base_utils import SIM_MAP

def parse_query(query: str, df_food_names, df_categories):
    q = query.lower()

    similar_to_raw = None
    m = re.search(r'\b(?:similar to|like|similar)\s+([a-z0-9\s]{1,80})', q)
    if m:
        cand = m.group(1).strip()
        cand = re.split(r'\b(which|that|which are|that are|and)\b', cand)[0].strip()
        similar_to_raw = cand

    category = None
    for cat in df_categories:
        if not isinstance(cat, str):
            continue
        cat_low = cat.lower()
        if re.search(r'\b' + re.escape(cat_low) + r'\b', q):
            category = cat
            break
    if category is None:
        for common in ['fruit', 'fruits', 'dairy', 'meat', 'vegetable', 'vegetables', 'grain', 'grains']:
            if re.search(r'\b' + common + r'\b', q):
                for cat in df_categories:
                    if isinstance(cat, str) and common.rstrip('s') in cat.lower():
                        category = cat
                        break
                if category:
                    break

    conditions = {}
    mentioned_nutrients = []
    for nk in SIM_MAP.keys():
        if f"high in {nk}" in q or f"high {nk}" in q or f"{nk} rich" in q:
            conditions[nk] = 'High'
            mentioned_nutrients.append(nk)
        elif f"low in {nk}" in q or f"low {nk}" in q or f"less {nk}" in q:
            conditions[nk] = 'Low'
            mentioned_nutrients.append(nk)
    if not mentioned_nutrients:
        for nk in SIM_MAP.keys():
            if re.search(r'\bhigh\b.*\b' + re.escape(nk) + r'\b', q) or re.search(r'\b' + re.escape(nk) + r'\b.*\bhigh\b', q):
                conditions[nk] = 'High'
                mentioned_nutrients.append(nk)

    return similar_to_raw, category, conditions, mentioned_nutrients
