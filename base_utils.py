import re
from difflib import get_close_matches

SIM_MAP = {
    'protein': 'Protein_scaled',
    'fat': 'Total lipid (fat)_scaled',
    'carb': 'Carbohydrate, by difference_scaled',
    'carbs': 'Carbohydrate, by difference_scaled',
    'energy': 'Energy (Atwater General Factors)_scaled',
    'water': 'Water_scaled',
    'ash': 'Ash_scaled',
    'calcium': 'Calcium, Ca_scaled',
    'iron': 'Iron, Fe_scaled',
    'magnesium': 'Magnesium, Mg_scaled'
}

LEVEL_MAP = {
    'protein': 'Protein_level',
    'fat': 'Total lipid (fat)_level',
    'carb': 'Carbohydrate, by difference_level',
    'carbs': 'Carbohydrate, by difference_level',
    'energy': 'Energy (Atwater General Factors)_level',
    'water': 'Water_level',
    'ash': 'Ash_level',
    'calcium': 'Calcium, Ca_level',
    'iron': 'Iron, Fe_level',
    'magnesium': 'Magnesium_level'
}

DEFAULT_SIM_FEATURES = [
    'Protein_scaled',
    'Total lipid (fat)_scaled',
    'Carbohydrate, by difference_scaled',
    'Energy (Atwater General Factors)_scaled'
]

W_COS = 0.7
W_EUC = 0.3
WEIGHT_MULTIPLIER = 2.5

def clean_text(s: str) -> str:
    return re.sub(r'[^a-z0-9\s]', ' ', str(s).lower()).strip()

def find_best_food_match(query_food: str, df_food_names, cutoff=0.6):
    if not query_food:
        return None
    q = query_food.lower().strip()
    candidates = [name for name in df_food_names if q in name.lower()]
    if candidates:
        return sorted(candidates, key=lambda x: len(x), reverse=True)[0]
    close = get_close_matches(q, [n.lower() for n in df_food_names], n=1, cutoff=cutoff)
    if close:
        match_lower = close[0]
        for n in df_food_names:
            if n.lower() == match_lower:
                return n
    return None
