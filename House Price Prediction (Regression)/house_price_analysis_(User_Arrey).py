import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Import ML models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

# Import evaluation metrics
from sklearn.metrics import mean_absolute_error, r2_score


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


# 1. Load and clean dataset

df = pd.read_csv("house_Price - cp.csv")
df = df.fillna(df.median(numeric_only=True))


# 2. Pick X and y

X = df.drop(columns=["price", "country", "date", "street", "statezip"])
y = df["price"]

X = pd.get_dummies(X, columns=["city"], drop_first=True)


# 3. Define the models for one random state

def build_models(seed):
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=seed),
        "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, random_state=seed
        ),
    }


# 4. Train and evaluate every model for every random state

results = []

for seed in RANDOM_STATES:
    print(f"Running random state {seed} ...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    for name, model in build_models(seed).items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results.append({
            "Seed": seed,
            "Model": name,
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2 Score": r2_score(y_test, y_pred),
        })

results_df = pd.DataFrame(results)


# 5. Table of all values

print("\n========== ALL RESULTS ==========")
print(results_df.round(2).to_string(index=False))


# 6. Best and worst model for each random state (based on R2 score)

summary = []

for seed, group in results_df.groupby("Seed", sort=False):
    best = group.loc[group["R2 Score"].idxmax()]
    worst = group.loc[group["R2 Score"].idxmin()]

    summary.append({
        "Seed": seed,
        "Best Model": best["Model"],
        "Best R2": best["R2 Score"],
        "Best MAE": best["MAE"],
        "Worst Model": worst["Model"],
        "Worst R2": worst["R2 Score"],
        "Worst MAE": worst["MAE"],
    })

summary_df = pd.DataFrame(summary)

print("\n========== BEST AND WORST FOR EACH SEED ==========")
print(summary_df.round(2).to_string(index=False))


# 7. Short description

print("\n========== DESCRIPTION ==========")
for row in summary:
    print(f"Random state {row['Seed']}: {row['Best Model']} is better, "
          f"{row['Worst Model']} is worse.")


# 8. Visualize MAE and R2 for all random states

def plot_metric(column, title):
    table = results_df.pivot(index="Model", columns="Seed", values=column)
    table.plot(kind="bar", figsize=(10, 5))
    plt.title(title)
    plt.xlabel("Machine Learning Models")
    plt.ylabel(column)
    plt.xticks(rotation=15)
    plt.legend(title="Random state")
    plt.tight_layout()
    plt.show()


plot_metric("MAE", "MAE Comparison of ML Models")
plot_metric("R2 Score", "R2 Score Comparison of ML Models")
