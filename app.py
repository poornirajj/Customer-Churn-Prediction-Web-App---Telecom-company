from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)
model = joblib.load('churn_model.pkl')

@app.route('/', methods=['GET','POST'])
def home():
    prediction = None
    if request.method == 'POST':
        age = int(request.form['age'])
        plan = request.form['plan']
        usage = int(request.form['usage'])
        monthly = float(request.form['monthly'])

        input_df = pd.DataFrame({
            'Age':[age],
            'Plan':[plan],
            'Usage':[usage],
            'MonthlyCharges':[monthly]
        })

        prediction = model.predict_proba(input_df)[0][1]  # probability of churn

    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
