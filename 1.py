import numpy as np
import pandas as pd
from scipy.integrate import odeint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

def model(P, t, r, K):
    return r * P * (1 - P / K)

def simulate(r, K):
    t = np.linspace(0, 5, 50)
    P0 = 10
    sol = odeint(model, P0, t, args=(r, K))
    sol = sol.flatten()
    return sol[-1], np.max(sol), np.mean(sol)

data = []

while len(data) < 1000:
    r = np.random.uniform(0.1, 2.5)
    K = np.random.uniform(50, 500)
    try:
        final_p, max_p, avg_p = simulate(r, K)
        data.append([r, K, final_p, max_p, avg_p])
    except:
        pass

df = pd.DataFrame(data, columns=["r","K","final","max","avg"])

X = df[["r","K"]]
y = df["final"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "Linear": LinearRegression(),
    "Ridge": Ridge(),
    "Lasso": Lasso(),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor(),
    "GradientBoost": GradientBoostingRegressor(),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor()
}

results = []

for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    r2 = r2_score(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    results.append([name, r2, rmse, mse])

res = pd.DataFrame(results, columns=["Model","R2","RMSE","MSE"])
res = res.sort_values(by="R2", ascending=False)

print(df.head())
print(res)
print("Best Model:")
print(res.iloc[0])