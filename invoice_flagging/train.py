from pathlib import Path

import joblib

from data_preprocessing import load_invoice_features, features, split_data, scale_feature
from model_evaluate import evaluate, train_random_forest_grid_search


def main():
    db_path = "data/inventory.db"
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)

    df = load_invoice_features(db_path)
    x, y = features(df)
    x_train, x_test, y_train, y_test = split_data(x, y)

    x_train_scaled, x_test_scaled, scaler = scale_feature(x_train, x_test)

    grid_search = train_random_forest_grid_search(x_train_scaled, y_train)
    print("\nBest Params:", grid_search.best_params_)
    print("Best CV F1:", round(grid_search.best_score_, 4))

    evaluate(grid_search, x_test_scaled, y_test, "Random Forest Classifier")

    model_bundle = {
        "model": grid_search.best_estimator_,
        "scaler": scaler,
        "feature_names": list(x.columns),
    }
    model_path = model_dir / "invoice_flag_rf_model.pkl"
    joblib.dump(model_bundle, model_path)

    print(f"\nBest model bundle saved: {model_path}")


if __name__ == "__main__":
    main()
