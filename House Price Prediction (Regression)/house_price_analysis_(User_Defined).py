import textwrap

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


# 0. Ask the user for the random state

def get_random_state():
    """Keep asking until the user enters a valid whole number."""
    while True:
        text = input("Enter a random state (whole number, e.g. 42): ").strip()
        try:
            value = int(text)
        except ValueError:
            print("Invalid input. Please enter a whole number.")
            continue

        if 0 <= value <= 2**32 - 1:
            return value
        print("Please enter a number between 0 and 4294967295.")


RANDOM_STATE = get_random_state()


# 1. Load and clean dataset

df = pd.read_csv("house_Price - cp.csv")
df = df.fillna(df.median(numeric_only=True))


# 2. Pick X and y

X = df.drop(columns=["price", "country", "date", "street", "statezip"])
y = df["price"]

X = pd.get_dummies(X, columns=["city"], drop_first=True)


# 3. Split dataset (80% training, 20% testing)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)


# 4. Define multiple ML models

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=RANDOM_STATE
    ),
    "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.08, random_state=RANDOM_STATE
    ),
}


# 5. Train and evaluate each model

results = []

for name, model in models.items():
    model.fit(X_train, y_train)

    # Predict house prices
    y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, y_pred),
        "R2 Score": r2_score(y_test, y_pred),
        "Train R2": r2_score(y_train, model.predict(X_train)),
    })


# 6. Display final comparison

results_df = pd.DataFrame(results)

print(f"\n========== MODEL COMPARISON (random state = {RANDOM_STATE}) ==========")
print(results_df[["Model", "MAE", "R2 Score"]].round(2).to_string(index=False))


# 7. Find the best model based on R2 score (using unrounded values)

ranked = results_df.sort_values("R2 Score", ascending=False).reset_index(drop=True)
best = ranked.iloc[0]

print("\nBest Model:", best["Model"])
print("Best R2 Score:", round(best["R2 Score"], 2))


# 8. --------------------------Print the description and observations (words only)---------------------------------------

def say(text):
    print(textwrap.fill(text, width=75, initial_indent="- ",
                        subsequent_indent="  "))


second = ranked.iloc[1]
worst = ranked.iloc[-1]
lowest_error = results_df.loc[results_df["MAE"].idxmin(), "Model"]
overfitted = results_df.loc[
    results_df["Train R2"] - results_df["R2 Score"] > 0.15, "Model"
].tolist()

if best["R2 Score"] >= 0.75:
    strength = "explains the house prices strongly"
elif best["R2 Score"] >= 0.50:
    strength = "explains the house prices only moderately"
else:
    strength = "explains the house prices weakly"

print("\n========== DESCRIPTION AND OBSERVATIONS ==========")
say("Task: predicting house prices from the features of each house, "
    "including the city.")
say("Models used: " + ", ".join(models) + ".")
say(f"Random state used: {RANDOM_STATE}. It controls the train/test split "
    "and the randomness inside the tree-based models.")
say(f"{best['Model']} performed best on the test data, followed by "
    f"{second['Model']}. {worst['Model']} performed worst.")

if lowest_error == best["Model"]:
    say(f"{best['Model']} also made the smallest average prediction error, "
        "so both evaluation measures agree.")
else:
    say(f"{lowest_error} made the smallest average prediction error, so the "
        "two evaluation measures do not fully agree on the best model.")

say(f"Overall, the best model {strength}.")

if overfitted:
    say("Signs of overfitting (much better on training data than on test "
        "data): " + ", ".join(overfitted) + ".")
else:
    say("No model showed a strong sign of overfitting.")

say("These observations apply to this random state only. A different value "
    "may change the ranking.")


# 9. Visualize MAE and R2 comparison

def plot_metric(column, title, ylabel):
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df[column])
    plt.title(f"{title} (random state = {RANDOM_STATE})")
    plt.xlabel("Machine Learning Models")
    plt.ylabel(ylabel)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()


plot_metric("MAE", "MAE Comparison of ML Models", "Mean Absolute Error")
plot_metric("R2 Score", "R2 Score Comparison of ML Models", "R2 Score")
