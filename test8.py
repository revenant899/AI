import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# 1. Завантаження даних
df = pd.read_csv('./assets/internship_candidates_final_numeric.csv')

# 2. Вхідні та цільові змінні
X = df[['Experience', 'Grade', 'EnglishLevel', 'Age', 'EntryTestScore']]
y = df['Accepted']

# 3. Розділення
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4. Побудова моделі
model = LogisticRegression()
model.fit(X_train, y_train)

# 5. Передбачення
y_pred = model.predict(X_test)

# 6. Візуалізація
import matplotlib.pyplot as plt 
plt.scatter(X_test['Experience'], X_test['EntryTestScore'], c=y_pred, cmap='coolwarm', edgecolor='k', s=100)
plt.title('Logistic Regression Predictions')
plt.xlabel('Experience')
plt.ylabel('Entry Test Score')
plt.colorbar(label='Predicted Class')
plt.show()

plt.scatter(X_test['Grade'], X_test['EntryTestScore'], c=y_pred, cmap='coolwarm', edgecolor='k', s=100)
plt.title('Logistic Regression Predictions')
plt.xlabel('Grade')
plt.ylabel('Entry Test Score')    
plt.colorbar(label='Predicted Class')
plt.show()

plt.scatter(X_test['Grade'], X_test['Age'], c=y_pred, cmap='coolwarm', edgecolor='k', s=100)
plt.title('Logistic Regression Predictions')
plt.xlabel('Grade')
plt.ylabel('Age')    
plt.colorbar(label='Predicted Class')
plt.show()

# 7. Передбачення для нових даних
new_data = pd.DataFrame({
    'Experience': [2, 1],
    'Grade': [9.1, 7.5],
    'EnglishLevel': [3, 1],
    'Age': [18, 27],
    'EntryTestScore': [900, 479]
})
predictions = model.predict(new_data)
print("Predictions for new data:", predictions)

# 6. Оцінка
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))