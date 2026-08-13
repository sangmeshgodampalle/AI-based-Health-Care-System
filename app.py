from flask import Flask, jsonify, redirect, render_template, request
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import os
import pandas as pd
import numpy as np
import joblib
import mysql.connector

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'



db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root",
    database="healthcare"
)
cursor = db.cursor()


@app.route('/')
def home():
    return render_template('home.html')

@app.route('/admin_dashboard')
def admin_dashboard():
    return render_template('admin_dashboard.html') 




@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        cursor.execute("SELECT * FROM users WHERE email=%s AND password=%s", (request.form['email'], request.form['password']))
        user = cursor.fetchone()
        if user:
            return redirect('/user_dashboard')  # or user dashboard
        else:
            error = "Invalid credentials!"
    return render_template('login.html', error=error)

@app.route('/register', methods=['GET', 'POST'])
def register():
    message = None
    if request.method == 'POST':
        cursor.execute("INSERT INTO users (name, email, password) VALUES (%s, %s, %s)", 
                       (request.form['name'], request.form['email'], request.form['password']))
        db.commit()
        message = "Registration successful!"
    return render_template('register.html', message=message)

@app.route('/admin', methods=['GET', 'POST'])
def admin_login():
    error = None
    if request.method == 'POST':
        if request.form['username'] == 'admin' and request.form['password'] == 'admin':
            return render_template('admin_dashboard.html')  # You can create this page
        else:
            error = "Invalid credentials!"
    return render_template('admin_login.html', error=error)

@app.route('/feedback', methods=['GET', 'POST'])
def feedback():
    message = None
    if request.method == 'POST':
        comment = request.form['comment']
        cursor.execute("INSERT INTO feedback (comment) VALUES (%s)", (comment,))
        db.commit()
        message = "Thank you for your feedback!"
    return render_template('feedback.html', message=message)

@app.route('/view_users')
def view_users():
    cursor.execute("SELECT id, name, email FROM users")
    users = cursor.fetchall()
    return render_template('view_users.html', users=users)

@app.route('/view_feedback')
def view_feedback():
    cursor.execute("SELECT id, comment FROM feedback")
    feedbacks = cursor.fetchall()
    return render_template('view_feedback.html', feedbacks=feedbacks)

# Load chatbot model
chatbot = joblib.load('chatbot_model.pkl')
skin_model = tf.keras.models.load_model('skin_disease_model_final.h5')

@app.route('/user_dashboard')
def user_dashboard():
    return render_template('user_dashboard.html')

# ----- Lung Cancer Prediction -----
# Load model and training columns

model = joblib.load('lung_cancer_xgb_model.pkl')
features = joblib.load('lung_features.pkl')

@app.route('/lung', methods=['GET', 'POST'])
def lung():
    result = None
    if request.method == 'POST':
        try:
            # Extract form data and build input DataFrame
            input_data = {
                'AGE': float(request.form['AGE']),
                'GENDER': int(request.form['GENDER']),
                'SMOKING': int(request.form['SMOKING']),
                'FINGER_DISCOLORATION': int(request.form['FINGER_DISCOLORATION']),
                'MENTAL_STRESS': int(request.form['MENTAL_STRESS']),
                'EXPOSURE_TO_POLLUTION': int(request.form['EXPOSURE_TO_POLLUTION']),
                'LONG_TERM_ILLNESS': int(request.form['LONG_TERM_ILLNESS']),
                'ENERGY_LEVEL': float(request.form['ENERGY_LEVEL']),
                'IMMUNE_WEAKNESS': int(request.form['IMMUNE_WEAKNESS']),
                'BREATHING_ISSUE': int(request.form['BREATHING_ISSUE']),
                'ALCOHOL_CONSUMPTION': int(request.form['ALCOHOL_CONSUMPTION']),
                'THROAT_DISCOMFORT': int(request.form['THROAT_DISCOMFORT']),
                'OXYGEN_SATURATION': float(request.form['OXYGEN_SATURATION']),
                'CHEST_TIGHTNESS': int(request.form['CHEST_TIGHTNESS']),
                'FAMILY_HISTORY': int(request.form['FAMILY_HISTORY']),
                'SMOKING_FAMILY_HISTORY': int(request.form['SMOKING_FAMILY_HISTORY']),
                'STRESS_IMMUNE': int(request.form['STRESS_IMMUNE']),
                'PULMONARY_DISEASE': int(request.form['PULMONARY_DISEASE'])
            }

            input_df = pd.DataFrame([input_data])
            input_df = input_df.reindex(columns=features, fill_value=0)

            prediction = model.predict(input_df)[0]
            result = int(prediction)

        except Exception as e:
            return f"An error occurred: {e}"

    return render_template('lung_prediction.html', result=result)


# ----- Skin Disease Detection -----
class_labels = [
    'Cellulitis',
    'Impetigo',
    'Athlete\'s Foot',
    'Nail Fungus',
    'Ringworm',
    'Cutaneous Larva Migrans',
    'Chickenpox',
    'Shingles'
]

@app.route('/skin', methods=['GET', 'POST'])
def skin():
    if request.method == 'POST':
        file = request.files['image']
        if file:
            path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(path)

            img = load_img(path, target_size=(128, 128))
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            pred = skin_model.predict(img_array)
            predicted_class_index = np.argmax(pred)
            predicted_label = class_labels[predicted_class_index]

            return render_template('skin_detection.html', result=predicted_label, img_path=path)
    return render_template('skin_detection.html', result=None)

@app.route('/chatbot', methods=['POST'])
def chatbot_route():
    user_query = request.form.get('message')
    if not user_query:
        return jsonify({'response': "Please enter a question."})
    try:
        response = chatbot.predict([user_query])[0]
        return f'<div class="response"><strong>Bot:</strong> {response}</div>'
    except Exception as e:
        return f'<div class="response"><strong>Bot:</strong> Error: {str(e)}</div>'


if __name__ == '__main__':
    app.run(debug=True)
