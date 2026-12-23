import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def ask(message):
    """Like input(), but typing q (or pressing Ctrl+C) stops the program."""
    try:
        text = input(message).strip()
    except (KeyboardInterrupt, EOFError):
        text = "q"
    if text.lower() in ("q", "quit", "exit"):
        print("\nProgram stopped.")
        sys.exit()
    return text


def ask_yes_no(message):
    while True:
        answer = ask(message + " (y/n, q to stop): ").lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please type y or n.")


def ask_number(message, low, high):
    """Keep asking until the user enters a whole number in the range."""
    while True:
        try:
            value = int(ask(message))
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"Please enter a whole number from {low} to {high}.")


# 1. Load data (ID is only a label, so it is not a feature)
# If persons were saved before, continue from the updated file
ORIGINAL_FILE = "segmentation data.csv"
UPDATED_FILE = "segmentation_updated.csv"
data_file = UPDATED_FILE if os.path.exists(UPDATED_FILE) else ORIGINAL_FILE

print("Type q at any question to stop the program.")
df = pd.read_csv(data_file, index_col="ID")[[
    "Sex", "Marital status", "Age", "Education",
    "Income", "Occupation", "Settlement size"
]]
print(f"Loaded {len(df)} customers from {data_file}")

FEATURES = list(df.columns)

# 2. Scale, so that large numbers like Income do not dominate
scaler = StandardScaler()
X = scaler.fit_transform(df)

seed = ask_number("Enter a random state (e.g. 42, q to stop): ", 0, 2**32 - 1)

# 3. Test different numbers of groups
print("\nGroups  Silhouette score (higher is better)")
scores = {}
for k in range(2, 23):
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(X)
    scores[k] = silhouette_score(X, labels)
    print(f"{k:>6}  {scores[k]:.3f}")

# The scores are close, so pick a number that is easy to explain
best_k = ask_number("\nEnter the number of groups (suggested 4, q to stop): ", 2, 23)

# 4. Make the groups
km = KMeans(n_clusters=best_k, random_state=seed, n_init=10)
df["Group"] = km.fit_predict(X)

print("\n========== GROUP SIZES ==========")
print(df["Group"].value_counts().sort_index().to_string())

print("\n========== AVERAGE OF EACH GROUP ==========")
print(df.groupby("Group").mean().round(2).T.to_string())

# 5. Add new persons and give each one an ID and a group

# Allowed range for each column, in the same order as the CSV
LIMITS = {
    "Sex": (0, 1),
    "Marital status": (0, 1),
    "Age": (18, 100),
    "Education": (0, 3),
    "Income": (0, 10_000_000),
    "Occupation": (0, 2),
    "Settlement size": (0, 2),
}


def ask_person(number):
    """Ask for one person's details as an array."""
    while True:
        text = ask(f"Person {number} (q to stop): ")
        parts = text.replace("[", " ").replace("]", " ").replace(",", " ").split()
        try:
            values = [int(p) for p in parts]
        except ValueError:
            print("Please enter whole numbers only.")
            continue

        if len(values) != len(FEATURES):
            print(f"Please enter exactly {len(FEATURES)} values.")
            continue

        wrong = [name for name, value in zip(FEATURES, values)
                 if not LIMITS[name][0] <= value <= LIMITS[name][1]]
        if wrong:
            print("Out of range:", ", ".join(wrong))
            continue
        return values


count = ask_number("\nHow many persons do you want to add? (q to stop) : ", 1, 100)

print("\nEnter each person as:")
print("[" + ", ".join(FEATURES) + "]")
for name, (low, high) in LIMITS.items():
    print(f"  {name}: {low} to {high}")
print("Example: [0, 1, 30, 1, 120000, 1, 1]\n")

persons = [ask_person(i + 1) for i in range(count)]

first_id = df.index.max() + 1
new_df = pd.DataFrame(
    persons,
    columns=FEATURES,
    index=pd.RangeIndex(first_id, first_id + count, name="ID"),
)

# Use the same scaler and model that were fitted on the old customers
new_df["Group"] = km.predict(scaler.transform(new_df[FEATURES]))

print("\n========== NEW PERSONS ==========")
print(new_df.to_string())

if ask_yes_no("\nDo you want to add these persons to the CSV?"):
    pd.concat([df, new_df]).to_csv(UPDATED_FILE)
    print("Saved to", UPDATED_FILE)
else:
    print("Not saved.")

# 6. Chart of the groups
plt.figure(figsize=(8, 5))
plt.scatter(df["Age"], df["Income"], c=df["Group"], cmap="tab10",
            vmin=0, vmax=9, s=12)

# New persons as large stars, coloured by their group
plt.scatter(new_df["Age"], new_df["Income"], c=new_df["Group"], cmap="tab10",
            vmin=0, vmax=9, marker="*", s=300, edgecolors="black",
            label="New persons")
for person_id, row in new_df.iterrows():
    plt.annotate(f"{person_id} (group {row['Group']})",
                 (row["Age"], row["Income"]), fontsize=8,
                 xytext=(8, 5), textcoords="offset points")
plt.legend()
plt.title("Customer Groups")
plt.xlabel("Age")
plt.ylabel("Income")
plt.tight_layout()
plt.show()