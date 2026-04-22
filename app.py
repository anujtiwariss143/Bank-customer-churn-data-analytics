from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

df = pd.read_csv("data.csv")

if 'customer_id' in df.columns:
    df.drop('customer_id', axis=1, inplace=True)

df = pd.get_dummies(df, drop_first=True)
df=pd.get_dummies( 'colum_name',drop_first=True)

X = df.drop('churn', axis=1)
y = df['churn']

feature_columns = X.columns

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = float(request.form['age'])
        balance = float(request.form['balance'])
        credit_score = float(request.form['credit_score'])

        
        input_df = pd.DataFrame([[0]*len(feature_columns)], columns=feature_columns)

        if 'credit_score' in feature_columns:
            input_df.at[0, 'credit_score'] = credit_score
        if 'age' in feature_columns:
            input_df.at[0, 'age'] = age
        if 'balance' in feature_columns:
            input_df.at[0, 'balance'] = balance

        
        input_scaled = scaler.transform(input_df)

        
        prediction = model.predict(input_scaled)

        result = "Customer Will Leave ❌" if prediction[0] == 1 else "Customer Will Stay ✅"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)