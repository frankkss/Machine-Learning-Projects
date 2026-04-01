from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

fileObj = open('model.obj', 'rb')
model = pickle.load(open('model.pkl', 'rb'))


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST', 'GET'])
def predict():
    temp_value = request.form['Temperature']
    arr = np.array([temp_value])
    arr = arr.astype(np.float64)
    pred = model.predict([arr])

    # Convert from dollars to pesos
    exchange_rate = 56.62  
    pred_in_pesos = float(pred) * exchange_rate
    
    return render_template('index.html', data=pred_in_pesos)


if __name__ == '__main__':
    app.run(debug=True)
