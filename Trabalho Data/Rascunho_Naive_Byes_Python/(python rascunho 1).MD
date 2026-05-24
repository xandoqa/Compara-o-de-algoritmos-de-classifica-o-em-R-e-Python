import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

df = pd.read_csv("Customer_Churn.csv")

df.rename(columns={"Call  Failure": "Call_Failure", "Subscription  Length": "Subscription_Length_Months", "Frequency of use": "Total_Number_Calls", "Frequency of SMS": "Total_Number_Text_Message", "Status": "Activity_Status", "Charge  Amount": "Charge_Amount", "Seconds of Use": "Seconds_of_Use", "Distinct Called Numbers":"Distinct_Called_Numbers", "Age Group": "Age_Group", "Tariff Plan": "Tariff_Plan", "Customer Value": "Customer_Value"}, inplace=True)

df["Activity_Status"] = (df["Activity_Status"] == 1).astype(int)
df["Tariff_Plan"] = (df["Tariff_Plan"] == 1).astype(int)

CAT_COLS = ["Activity_Status", "Tariff_Plan", "Complains", "Age_Group", "Charge_Amount", "Churn"]
NUM_COLS = ["Call_Failure", "Subscription_Length_Months", "Total_Number_Calls", "Total_Number_Text_Message", "Seconds_of_Use", "Distinct_Called_Numbers", "Age", "Customer_Value"]

df.describe(include="all")
(df[NUM_COLS] < 0).sum()
df.isna().sum()

X_cat = df[CAT_COLS[:-1]].copy()   
X_num = df[NUM_COLS].copy()         
y = df["Churn"].astype(int)

le = LabelEncoder()
for col in X_cat.columns:
    X_cat[col] = le.fit_transform(X_cat[col])

X_cat_train, X_cat_test, X_num_train, X_num_test, y_train, y_test = train_test_split(X_cat, X_num, y, test_size=0.2, random_state=42, stratify=y)

nb_cat = CategoricalNB(alpha=1)
nb_cat.fit(X_cat_train, y_train)

nb_num = GaussianNB()
nb_num.fit(X_num_train, y_train)

log_proba = nb_cat.predict_log_proba(X_cat_test) + nb_num.predict_log_proba(X_num_test)
y_pred = np.argmax(log_proba, axis=1)

confusion_matrix(y_test, y_pred)
classification_report(y_test, y_pred)
accuracy_score(y_test, y_pred)