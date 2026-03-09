from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error , r2_score,mean_squared_error



def train_linear_regression(X_train,y_train):
    model=LinearRegression()
    model.fit(X_train,y_train)
    return model

def train_decission_tree(X_train,y_train,max_depth=4):
    model=DecisionTreeRegressor(max_depth=max_depth,random_state=42)
    model.fit(X_train,y_train)
    return model


def train_random_forest(X_train,y_train,max_depth=4):
    model=RandomForestRegressor(max_depth=max_depth,random_state=42)
    model.fit(X_train,y_train)
    return model


def evaluate(model, x_test, y_test, model_name):

    y_pred=model.predict(x_test)

    mae=mean_absolute_error(y_test,y_pred)
    rmse=mean_squared_error(y_test,y_pred)
    r2=r2_score(y_test,y_pred)*100

    print(f"\n{model_name} Performance:")
    print(f"MAE :{mae:2f}")
    print(f"RMSE :{rmse:2f}")
    print(f"R2:{r2:2f}%")
 
    return {
        "model_name":model_name,
        "mae":mae,
        "rmse":rmse,
        "r2":r2
    }

