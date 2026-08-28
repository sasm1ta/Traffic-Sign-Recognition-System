"""
train_models.py
-----------------
Defines and trains the 5 classical ML algorithms compared in this project.
"""
import time
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

SEED = 42


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM (RBF Kernel)": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    }


def train_all(F_train, y_train, F_test, y_test, verbose=True):
    """Trains every model, returns (trained_models_dict, baseline_results_list)."""
    models = get_models()
    trained = {}
    rows = []
    for name, m in models.items():
        t0 = time.time()
        m.fit(F_train, y_train)
        fit_t = time.time() - t0
        pred = m.predict(F_test)
        acc = accuracy_score(y_test, pred)
        trained[name] = m
        rows.append({"Algorithm": name, "Train Time (s)": round(fit_t, 3), "Clean Test Accuracy": acc})
        if verbose:
            print(f"{name:22s}  clean accuracy = {acc*100:6.2f}%   (trained in {fit_t:.2f}s)")
    return trained, rows
