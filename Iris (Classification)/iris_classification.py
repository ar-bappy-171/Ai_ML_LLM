import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score


# 0. Ask the user for several random states

def get_random_states():
    """Keep asking until the user enters valid whole numbers."""
    while True:
        text = input("Enter random states (e.g. 5, 10, 21, 42, 100): ")
        parts = text.replace("[", " ").replace("]", " ").replace(",", " ").split()
        try:
            values = [int(p) for p in parts]
        except ValueError:
            print("Invalid input. Please enter whole numbers only.")
            continue

        if values and all(0 <= v <= 2**32 - 1 for v in values):
            return list(dict.fromkeys(values))  # remove repeated values
        print("Please enter numbers between 0 and 4294967295.")


RANDOM_STATES = get_random_states()


# 1. Load dataset

df = pd.read_csv("Iris.csv")


# 2. Pick X and y (Id is only a row number, so it is not a feature)

X = df.drop(columns=["Id", "Species"])
y = df["Species"]


# 3. Define the models for one random state

def build_models(seed):
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression()
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=seed
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM": make_pipeline(StandardScaler(), SVC()),
        "Naive Bayes": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=seed),
    }


# 4. Train and evaluate (80% training, 20% testing)

results = []

for seed in RANDOM_STATES:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    for name, model in build_models(seed).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        right = int((y_pred == y_test).sum())
        results.append({
            "Seed": seed,
            "Model": name,
            "Right Guesses": f"{right} of {len(y_test)}",
            "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
        })

results_df = pd.DataFrame(results)


# 5. Table of all values

print("\n========== ALL RESULTS ==========")
print(results_df.to_string(index=False))


# 6. Best and worst models for each random state (ties are listed together)

summary = []

for seed, group in results_df.groupby("Seed", sort=False):
    high = group["Accuracy (%)"].max()
    low = group["Accuracy (%)"].min()

    best = ", ".join(group.loc[group["Accuracy (%)"] == high, "Model"])
    worst = ", ".join(group.loc[group["Accuracy (%)"] == low, "Model"])

    if high == low:
        best, worst = "All tied", "All tied"

    summary.append({
        "Seed": seed,
        "Best Model": best,
        "Best (%)": high,
        "Worst Model": worst,
        "Worst (%)": low,
    })

print("\n========== BEST AND WORST FOR EACH SEED ==========")
print(pd.DataFrame(summary).to_string(index=False))


# 7. Short description

print("\n========== DESCRIPTION ==========")
for row in summary:
    if row["Best Model"] == "All tied":
        print(f"Random state {row['Seed']}: all models performed equally.")
    else:
        print(f"Random state {row['Seed']}: better: {row['Best Model']}; "
              f"worse: {row['Worst Model']}.")


# 8. Visualize accuracy for all random states

table = results_df.pivot(index="Model", columns="Seed", values="Accuracy (%)")
table.plot(kind="bar", figsize=(13, 6))
plt.title("Accuracy Comparison of Classification Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.xticks(rotation=15)
plt.legend(title="Random state", loc="center left", bbox_to_anchor=(1, 0.5))
plt.tight_layout()
plt.show()