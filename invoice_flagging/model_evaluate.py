from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import GridSearchCV


def train_random_forest_grid_search(x_train, y_train):
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 10],
        "min_samples_leaf": [1, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": [None, "balanced"],
    }

    scorer = make_scorer(f1_score)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        verbose=2,
        n_jobs=1,
    )
    grid_search.fit(x_train, y_train)
    return grid_search


def evaluate(model, x_test, y_test, model_name):
    y_pred = model.predict(x_test)

    print(f"\n{model_name} Performance:")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report :")
    print(classification_report(y_test, y_pred, digits=2, zero_division=0))
    print("Confusion Matrix :")
    print(confusion_matrix(y_test, y_pred))

    return {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
    }
