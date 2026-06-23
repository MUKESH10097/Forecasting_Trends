import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv('train.csv')
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)


monthly_sales = df.set_index('Order Date').resample('M')['Sales'].sum().reset_index()
monthly_sales.columns = ['Date', 'Sales']

print(monthly_sales.shape)
print(monthly_sales.head())


plt.figure(figsize=(10, 5))
plt.plot(monthly_sales['Date'], monthly_sales['Sales'], marker='o')
plt.title('Monthly Sales Trend')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.tight_layout()
plt.savefig('monthly_sales_trend.png')
plt.show()


monthly_sales['Month_Index'] = np.arange(len(monthly_sales))
monthly_sales['Month'] = monthly_sales['Date'].dt.month

month_dummies = pd.get_dummies(monthly_sales['Month'], prefix='M', drop_first=True)
X = pd.concat([monthly_sales[['Month_Index']], month_dummies], axis=1)
y = monthly_sales['Sales']


split_index = int(len(X) * 0.8)
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

#Train model
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#Evaluate
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")


plt.figure(figsize=(10, 5))
plt.plot(monthly_sales['Date'], monthly_sales['Sales'], label='Actual', marker='o')
plt.plot(monthly_sales['Date'][split_index:], y_pred, label='Predicted', marker='o', color='red')
plt.title('Actual vs Predicted Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.show()

