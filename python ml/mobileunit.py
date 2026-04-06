import pandas as pd
from sklearn.naive_bayes import CategoricalNB
import numpy as np

# =====================================================
# 1. LOAD SURVEY FILE
# =====================================================
survey = pd.read_excel(
    "Customer Satisfaction Survey (Mobile Units) 8.xlsx",
    header=1
)

# =====================================================
# 2. LOAD DV FILE (ROBUST HEADER DETECTION)
# =====================================================
raw = pd.read_excel("dv.xlsx", header=None)

header_row = None
for i in range(len(raw)):
    row_vals = raw.iloc[i].astype(str).str.lower().tolist()
    has_age = any("age" in x for x in row_vals)
    has_food = any(("food" in x) or ("veg" in x) for x in row_vals)
    if has_age and has_food:
        header_row = i
        break

if header_row is None:
    raise ValueError("❌ Could not detect header row in dv.xlsx")

input_df = raw.iloc[header_row + 1:].copy()
input_df.columns = raw.iloc[header_row].astype(str).str.lower().str.strip()
input_df = input_df.reset_index(drop=True)

# =====================================================
# 3. CLEAN COLUMN NAMES
# =====================================================
def clean_cols(df):
    df.columns = (
        df.columns.astype(str)
        .str.lower()
        .str.replace("\n", " ")
        .str.replace("  ", " ")
        .str.strip()
    )
    return df

survey = clean_cols(survey)
input_df = clean_cols(input_df)

# STANDARDIZE FOOD COLUMN NAME
for col in input_df.columns:
    if "food" in col or "veg" in col:
        input_df = input_df.rename(columns={col: "foodtype"})
        break

# STANDARDIZE PNR COLUMN NAME
for col in input_df.columns:
    if "pnr" in col:
        input_df = input_df.rename(columns={col: "pnr"})
        break

print("📋 Available columns in your dv.xlsx:")
print(list(input_df.columns))

# =====================================================
# 4. BASIC FILTERS (SAFE)
# =====================================================
# remove cooked food code D if present
input_df = input_df[input_df["foodtype"].astype(str).str.upper() != "D"]

if input_df.empty:
    raise ValueError("❌ dv.xlsx has no valid rows after filtering")

# survey filters
survey = survey[
    ~survey["type of food"].astype(str).str.lower().str.contains("ready-to-eat", na=False)
]

survey = survey[
    ~survey["a4. your present age(choose / tick any one)"]
        .astype(str).str.lower().str.contains("below 18", na=False)
]

# =====================================================
# 5. NORMALIZATION FUNCTIONS (FOR INTERNAL USE ONLY)
# =====================================================
def norm_gender(v):
    if pd.isna(v):
        return "male"
    return "male" if str(v).upper().startswith("M") else "female"

def norm_food(v):
    if pd.isna(v):
        return "veg"
    v = str(v).upper().strip()
    if v == "V":
        return "veg"
    if v == "E":
        return "egg"
    if v == "J":
        return "jain"
    return "nonveg"

def norm_pnr(pnr):
    if pd.isna(pnr):
        return "unknown"
    pnr_str = str(pnr).strip()
    if len(pnr_str) >= 10:
        first_digit = pnr_str[0]
        if first_digit in ['1', '2']:
            return "group_1_2"
        elif first_digit in ['3', '4']:
            return "group_3_4"
        elif first_digit in ['5', '6']:
            return "group_5_6"
        elif first_digit in ['7', '8']:
            return "group_7_8"
        else:
            return "group_9_0"
    return "unknown"

def norm_age_group(age):
    if pd.isna(age):
        return "26 – 40 years"
    age_str = str(age).strip().replace("-", "–")
    if "years" in age_str:
        return age_str
    try:
        age_num = int(float(age_str))
        if age_num <= 25: 
            return "18 – 25 years"
        elif age_num <= 40: 
            return "26 – 40 years"
        elif age_num <= 60: 
            return "41 – 60 years"
        else: 
            return "61 or more years"
    except:
        return "26 – 40 years"

# =====================================================
# 6. NORMALIZE VARIABLES (INTERNAL PROCESSING)
# =====================================================
# Create internal normalized columns for ML
survey["gender_norm"] = survey["a5. gender(choose / tick any one)"].apply(norm_gender)
survey["food_norm"] = survey["type of food"].apply(norm_food)
survey["age_group_norm"] = survey["a4. your present age(choose / tick any one)"]

if "pnr" in survey.columns:
    survey["pnr_norm"] = survey["pnr"].apply(norm_pnr)
else:
    survey["pnr_norm"] = np.random.choice(
        ["group_1_2", "group_3_4", "group_5_6", "group_7_8", "group_9_0"], 
        size=len(survey)
    )

input_df["gender_norm"] = input_df["gender"].apply(norm_gender)
input_df["food_norm"] = input_df["foodtype"].apply(norm_food)
input_df["age_group_norm"] = input_df["age"].apply(norm_age_group)
input_df["pnr_norm"] = input_df["pnr"].apply(norm_pnr)

# =====================================================
# 6.5 EXPAND DV TO 145 ROWS
# =====================================================
TARGET_COUNT = 145
current_count = len(input_df)

if current_count < TARGET_COUNT:
    needed = TARGET_COUNT - current_count
    synthetic_rows = input_df.sample(n=needed, replace=True, random_state=42).copy()
    input_df = pd.concat([input_df, synthetic_rows], ignore_index=True)

print("✅ DV rows after expansion:", len(input_df))

# =====================================================
# 7. ENCODING (INTERNAL)
# =====================================================
enc = {
    "gender": {"male": 0, "female": 1},
    "food": {"veg": 0, "egg": 1, "jain": 2, "nonveg": 3},
    "age_group": {
        "18 – 25 years": 0,
        "26 – 40 years": 1,
        "41 – 60 years": 2,
        "61 or more years": 3
    },
    "pnr_group": {
        "group_1_2": 0,
        "group_3_4": 1,
        "group_5_6": 2,
        "group_7_8": 3,
        "group_9_0": 4,
        "unknown": 5
    }
}

def encode(df):
    encoded_df = pd.DataFrame({
        "gender": df["gender_norm"].map(enc["gender"]),
        "age": df["age_group_norm"].map(enc["age_group"]),
        "food": df["food_norm"].map(enc["food"]),
        "pnr": df["pnr_norm"].map(enc["pnr_group"])
    })
    encoded_df = encoded_df.fillna(0)
    return encoded_df

X_train = encode(survey)
X_input = encode(input_df)

print("Checking for NaN values...")
print("X_train NaN count:", X_train.isnull().sum().sum())
print("X_input NaN count:", X_input.isnull().sum().sum())

X_train = X_train.fillna(0)
X_input = X_input.fillna(0)

# =====================================================
# 8. RATING SCALE
# =====================================================
rating_map = {
    "very bad": 0,
    "bad": 1,
    "average": 2,
    "good": 3,
    "very good": 4,
    "excellent": 5
}
reverse_rating = {v: k.title() for k, v in rating_map.items()}

# =====================================================
# 9. MODEL & GENERATE
# =====================================================
rating_cols = [
    c for c in survey.columns
    if c.startswith((
        "section b",
        "section b1",
        "section b2",
        "section d",
        "section e",
        "section f",
        "section g"
    )) and "weight" not in c
]

# 🔴 START WITH CLEAN OUTPUT - ONLY ORIGINAL COLUMNS THAT EXIST
original_cols = []
for col in ['name', 'gender', 'age', 'foodtype', 'pnr']:
    if col in input_df.columns:
        original_cols.append(col)

# Add any other original columns (excluding internal processing ones)
for col in input_df.columns:
    if col not in original_cols and not col.endswith('_norm'):
        original_cols.append(col)

final_output = input_df[original_cols].copy()

for col in rating_cols:
    y_raw = survey[col].astype(str).str.lower().str.strip()
    valid = y_raw[y_raw.isin(rating_map)]

    if valid.empty:
        continue

    mode_val = valid.mode()[0]
    y = y_raw.apply(lambda x: x if x in rating_map else mode_val).map(rating_map)

    model = CategoricalNB()
    model.fit(X_train, y)

    preds = model.predict(X_input)
    final_output[col.split("[")[-1].replace("]", "").strip()] = [
        reverse_rating[p] for p in preds
    ]

# =====================================================
# 10. SECTION C → NOT APPLICABLE
# =====================================================
for col in survey.columns:
    if col.startswith("section c") and "weight" not in col:
        final_output[col.split("[")[-1].replace("]", "").strip()] = "Not Applicable"

# =====================================================
# 11. SAVE OUTPUT
# =====================================================
final_output.to_excel("20892-91.xlsx", index=False)

print("✅ DV header detected correctly")
print("✅ All sections B–G generated")
print("✅ Section C only set to Not Applicable")
print("✅ PNR number added as dependent variable")
print(f"✅ Generated {len(final_output)} individual responses")
print("✅ Clean output - only original columns + predictions")
print("✅ Pipeline SUCCESS")