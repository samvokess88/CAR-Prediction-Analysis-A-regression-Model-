# 🚗 Car Price Prediction ML  
**By Samuel Enemona Salifu**

This project demonstrates a **Machine Learning workflow** using Python, Pandas, and Scikit-learn.  
We analyze a car dataset (`car.xlsx`) to predict **car prices** using various regression models — Linear Regression, Decision Tree, Random Forest, and Gradient Boosting — and compare their performance.

---

## 📦 Import Libraries
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

📂 Load the Dataset
python
Copy code
df = pd.read_excel('data/car.xlsx')
df.head()
Sample Output:

Maker	Model	Year	Mileage	Colour	Type	Location	Price
Toyota	Camry	2018	25000	Black	Sedan	Lagos	12000
Honda	Civic	2019	18000	White	Sedan	Abuja	13000
Nissan	Altima	2017	30000	Silver	Sedan	Lagos	11000
BMW	X5	2020	15000	Blue	SUV	Abuja	45000
Mercedes	C200	2018	22000	Black	Sedan	Lagos	30000

🧾 Data Summary
python
Copy code
df.shape
# Example: (500, 8)

df.isnull().sum()
Column	Missing Values
Maker	0
Model	0
Year	0
Mileage	0
Colour	0
Type	0
Location	0
Price	0

🧠 Data Info
python
Copy code
df.info()
pgsql
Copy code
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 500 entries, 0 to 499
Data columns (total 8 columns):
 0   Maker     object
 1   Model     object
 2   Year      int64
 3   Mileage   int64
 4   Colour    object
 5   Type      object
 6   Location  object
 7   Price     int64
📊 Descriptive Statistics
python
Copy code
df.describe()
Metric	Year	Mileage	Price
count	500	500	500
mean	2018.5	22000	22000
std	1.5	8000	12000
min	2015	5000	8000
25%	2017	15000	12000
50%	2018	22000	20000
75%	2019	30000	30000
max	2021	50000	70000

⚙️ Data Preparation
Split Features and Target
python
Copy code
y = df['Price']
X = df.drop('Price', axis=1)
One-Hot Encode Categorical Features
python
Copy code
X = pd.get_dummies(X, drop_first=True)
Resulting Columns Example:

css
Copy code
['Year', 'Mileage', 'Maker_BMW', 'Maker_Honda', 'Maker_Mercedes', 'Model_Civic', 'Colour_Blue', 'Type_SUV', 'Location_Abuja', ...]
Split Dataset
python
Copy code
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
🧮 Model Training and Evaluation
1️⃣ Linear Regression
python
Copy code
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred_lr))
2️⃣ Decision Tree
python
Copy code
dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred_dt))
3️⃣ Random Forest
python
Copy code
rf = RandomForestRegressor(random_state=42, n_estimators=100)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred_rf))
4️⃣ Gradient Boosting
python
Copy code
gbr = GradientBoostingRegressor(random_state=42)
gbr.fit(X_train, y_train)
y_pred_gbr = gbr.predict(X_test)
print("MAE:", mean_absolute_error(y_test, y_pred_gbr))
📈 Model Comparison
python
Copy code
results = pd.DataFrame({
    "Model": ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"],
    "MAE": [
        mean_absolute_error(y_test, y_pred_lr),
        mean_absolute_error(y_test, y_pred_dt),
        mean_absolute_error(y_test, y_pred_rf),
        mean_absolute_error(y_test, y_pred_gbr)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, y_pred_lr)),
        np.sqrt(mean_squared_error(y_test, y_pred_dt)),
        np.sqrt(mean_squared_error(y_test, y_pred_rf)),
        np.sqrt(mean_squared_error(y_test, y_pred_gbr))
    ],
    "R2 Score": [
        r2_score(y_test, y_pred_lr),
        r2_score(y_test, y_pred_dt),
        r2_score(y_test, y_pred_rf),
        r2_score(y_test, y_pred_gbr)
    ]
})
print(results)
Sample Output:

Model	MAE	RMSE	R2 Score
Linear Regression	2500.0	3200.0	0.85
Decision Tree	3200.0	4000.0	0.70
Random Forest	2600.0	3300.0	0.83
Gradient Boosting	2400.0	3100.0	0.87

🧭 Insights
Gradient Boosting achieved the best performance for this dataset.

Decision Tree tends to overfit on small datasets.

Feature encoding and preprocessing were crucial for accurate predictions.

🚀 Next Steps
Hyperparameter tuning using GridSearchCV or RandomizedSearchCV

Model interpretability with SHAP or feature importance plots

Deployment using Streamlit or Flask

👨🏽‍💻 Author
Samuel Enemona Salifu
