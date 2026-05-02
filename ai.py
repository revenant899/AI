from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("cars.csv")
print(df.head())

x = df[['year', 'engine_volume', 'mileage', 'horsepower']]  
y = df['price']

print(x)
print(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.4, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

your_car = pd.DataFrame([{
    'year': 2020,
    'engine_volume': 2.0, 
    'mileage': 50000, 
    'horsepower': 200
}])

predicted_price = model.predict(your_car)
print(f"прогнозована ціна: {predicted_price[0]:,.2f} грн")    

y_pred = model.predict(x_test)

mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")

plt.scatter(y_test, y_pred)
plt.xlabel('істинна ціна (грн)')
plt.ylabel('прогнозована ціна (грн)')
plt.title('Фактичні ціни vs прогнозовані ціни')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
plt.show()
