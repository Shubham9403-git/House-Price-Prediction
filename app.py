from flask import Flask, render_template, request
from model import prediction_accuracy_for_input_lr, get_location_names

app = Flask(__name__)

@app.route('/')
def index():
    locations = get_location_names()
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        location = request.form['location']
        sqft = float(request.form['sqft'])
        bath = int(request.form['bath'])
        bhk = int(request.form['bhk'])

        pred_price = prediction_accuracy_for_input_lr(location, sqft, bath, bhk)

        locations = get_location_names()
        return render_template(
            'index.html',
            locations=locations,
            prediction_text=f"Predicted Price: {pred_price:.2f} Lakhs",
        )
    except Exception as e:
        locations = get_location_names()
        return render_template('index.html', locations=locations, prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
