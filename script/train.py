import joblib
from pathlib import Path

from data_preprocessing import load_invoice_data,features,split_data
from model_evaluate import (
    train_linear_regression,
    train_decission_tree,
    train_random_forest,
    evaluate
)

def main():
    db_path = "data/inventory.db"
    model_dir=Path("models")
    model_dir.mkdir(exist_ok=True)


    df=load_invoice_data(db_path)
   
    X, y = features(df)
    x_train, x_test, y_train, y_test = split_data(X, y)

    lr_model=train_linear_regression(x_train,y_train)
    dt_model=train_decission_tree(x_train,y_train)
    rf_model=train_random_forest(x_train,y_train)


    results=[]
    results.append(evaluate(lr_model,x_test,y_test,"Linear Regression"))
    results.append(evaluate(dt_model,x_test,y_test,"Decision Tree Regression"))
    results.append(evaluate(rf_model,x_test,y_test,"Random Forest Regression"))

    best_model_info=min(results,key=lambda X:X["mae"])
    best_model_name=best_model_info["model_name"]


    best_model={
        "Linear Regression":lr_model,
        "Decision Tree Regression":dt_model,
        "Random Forest Regression":rf_model
    }[best_model_name]

    model_path=model_dir/"predict_freight_model.pkl"
    joblib.dump(best_model,model_path)

    print(f"\nBest model saved :{best_model_name}")
    print(f"Model path: {model_path}")

if __name__=="__main__":
    main()

