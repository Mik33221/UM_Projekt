from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer

def build_model(name, seed=42):
    common = [("imputer", SimpleImputer(strategy="median"))]
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "cart":
        from sklearn.pipeline import Pipeline
        return Pipeline(common + [("select", SelectKBest(f_regression, k="all")),
            ("model", DecisionTreeRegressor(max_depth=10, min_samples_leaf=3, random_state=seed))])
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "svr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVR(kernel="rbf", C=10, epsilon=0.1))
    if name == "mlp":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True,
                         max_iter=800, random_state=seed))
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return make_pipeline(SimpleImputer(strategy="median"),
                             LGBMRegressor(n_estimators=300, learning_rate=.03,
                                           num_leaves=31, random_state=seed, verbosity=-1))
    if name == "catboost":
        from catboost import CatBoostRegressor
        return make_pipeline(SimpleImputer(strategy="median"),
                             CatBoostRegressor(iterations=500, depth=6, learning_rate=.03,
                                               verbose=False, random_seed=seed))
    raise ValueError(f"Nieznany model cechowy: {name}")
