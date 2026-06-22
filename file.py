from gettext import install

import pandas as pd

data1 = pd.read_csv('archive/data.csv')
print(data1.head())
print(data1.shape)
print(data1.info())
print(data1.columns)

#Checking null values
print(data1.isnull().sum())

print(data1.dtypes)

#Checking for unique values in categorical columns
for col in ['date','street','city','statezip','country']:
  print(col, data1[col].unique())

#Converting date to datetime format
data1['date'] = pd.to_datetime(data1['date'])

#extracting useful info
data1['sale_year'] = data1['date'].dt.year
data1['sale_month'] = data1['date'].dt.month

#drop the date column
data1.drop('date',axis = 1, inplace=True)

#Encoding categorical columns
import pip
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for col in ['street', 'city','statezip','country']:
  data1[col] = le.fit_transform(data1[col])

#Creating X and Y
X = data1.drop('price',axis = 1)
Y = data1['price']


from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state = 42)

print(X_train.shape)
print(X_test.shape)
print(Y_train.shape)
print(Y_test.shape)

#training the model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, Y_train)

#make predictions
Y_pred  = model.predict(X_test)

#Evaluate the model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
mae = mean_absolute_error(Y_test, Y_pred)
rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
r2 = r2_score(Y_test, Y_pred)

print('Mean Absolute Error:',mae)
print('Root Mean Squared Error:',rmse)
print('R2_score:',r2)


print(model.coef_)

print(data1['price'].describe())

print((data1['price'] == 0).sum())
data1 = data1[data1['price'] > 0]

print((data1['price'] == 0).sum())

#Rebuilding the model after removing zero price entries
X = data1.drop('price',axis=1)
Y = data1['price']

from sklearn.model_selection import train_test_split
X_train ,X_test, Y_train, Y_test = train_test_split(X,Y, test_size = 0.2, random_state = 42)

#Changing model to Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(
  n_estimators = 200,
  random_state= 42,
  n_jobs = 1
)

rf.fit(X_train, Y_train)
Y_pred = rf.predict(X_test)

#Model evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
print("Random Forest Regressor Evaluation:")
print("MAE:", mean_absolute_error(Y_test,Y_pred))
print("RMSE:", np.sqrt(mean_squared_error(Y_test,Y_pred)))
print("R2_score:",r2_score(Y_test,Y_pred))

#Changing model to Catboost Regressor

from catboost import CatBoostRegressor
cb = CatBoostRegressor(
  iterations = 1000, 
  learning_rate = 0.05,
  depth = 6,
  verbose = 0,
  random_state = 42
)
cb.fit(X_train, Y_train)

Y_pred = cb.predict(X_test)

#Evaluating the model
print("CatBoost Regressor Evaluation:")
print("MAE:", mean_absolute_error(Y_test, Y_pred))
print("RMSE:",np.sqrt(mean_squared_error(Y_test, Y_pred)))
print("R2_score:", r2_score(Y_test,Y_pred))

#Changing model to XGBoost Regressor
from xgboost import XGBRegressor

xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    random_state=42
)

xgb.fit(X_train, Y_train)

Y_pred_xgb = xgb.predict(X_test)

print("XGBoost Regressor Evaluation:")
print("MAE:", mean_absolute_error(Y_test, Y_pred_xgb))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, Y_pred_xgb)))
print("R2_score:", r2_score(Y_test, Y_pred_xgb))
