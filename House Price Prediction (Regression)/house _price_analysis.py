
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Import ML models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

# Import evaluation metrics
from sklearn.metrics import mean_absolute_error, r2_score


# 1. Load and clean dataset

df = pd.read_csv("house_Price - cp.csv")

df = df.fillna(df.median(numeric_only=True))


# 2. Pick X and y

X = df.drop(columns=["price" , "country" , "date" , "street" , "statezip"])
y = df["price"]

X = pd.get_dummies(X, columns=['city'], drop_first=True)


# 3. Split dataset (80% training, 20% testing)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. Define multiple ML models

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "KNN": make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=5)
    ),

    "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
    max_iter=200,
    learning_rate=0.08,
    random_state=42
    )
    
}


# 5. Train and evaluate each model

results = []

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict exam scores
    y_pred = model.predict(X_test)

    # Calculate performance
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "R2 Score": round(r2, 2)
    })

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("R2 Score:", round(r2, 2))


# 6. Display final comparison

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# 7. Find the best model based on R2 score

best_model = results_df.loc[results_df["R2 Score"].idxmax()]

print("\nBest Model:", best_model["Model"])
print("Best R2 Score:", best_model["R2 Score"])


# 8. Visualize MAE comparison

plt.figure(figsize=(8, 5))

plt.bar(results_df["Model"], results_df["MAE"])

plt.title("MAE Comparison of ML Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Mean Absolute Error")

plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# 9. Visualize R2 comparison

plt.figure(figsize=(8, 5))

plt.bar(results_df["Model"], results_df["R2 Score"])

plt.title("R2 Score Comparison of ML Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("R2 Score")

plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
