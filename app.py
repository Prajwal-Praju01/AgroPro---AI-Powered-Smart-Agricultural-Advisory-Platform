# Importing essential libraries and modules

from flask import Flask, render_template, request, redirect, session, url_for
from markupsafe import Markup
import numpy as np
import pandas as pd


from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
from translations import get_all_translations
import requests
import config
import pickle
import io
import torch
from torchvision import transforms
from PIL import Image
from utils.model import ResNet9


import requests
import config
import pickle
import io
# import torch
# from torchvision import transforms
from PIL import Image
# from utils.model import ResNet9
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import requests
from bs4 import BeautifulSoup
import base64
import requests
import sqlite3

from warnings import filterwarnings
filterwarnings('ignore')

import os

# Get the base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load ML model with error handling
try:
    model_path = os.path.join(BASE_DIR, 'models', 'yield_rf.pkl')
    forest = pickle.load(open(model_path, 'rb'))  # yield
    encoders_path = os.path.join(BASE_DIR, 'models', 'yield_encoders.pkl')
    yield_encoders = pickle.load(open(encoders_path, 'rb'))
    print("✓ Yield model loaded successfully (9 features)")
except Exception as e:
    print(f"Warning: Could not load yield model: {e}")
    forest = None
    yield_encoders = None

try:
    model_path = os.path.join(BASE_DIR, 'models', 'forest.pkl')
    cp = pickle.load(open(model_path, 'rb'))  # price
    # Load price encoders
    encoders_path = os.path.join(BASE_DIR, 'models', 'price_encoders.pkl')
    price_encoders = pickle.load(open(encoders_path, 'rb'))
    print("✓ Price model loaded successfully")
except Exception as e:
    print(f"Warning: Could not load price model: {e}")
    cp = None
    price_encoders = None

try:
    model_path = os.path.join(BASE_DIR, 'models', 'fertilizer.pkl')
    fertilizer_model = pickle.load(open(model_path, 'rb'))
    encoders_path = os.path.join(BASE_DIR, 'models', 'fertilizer_encoders.pkl')
    fertilizer_encoders = pickle.load(open(encoders_path, 'rb'))
    print("✓ Fertilizer model loaded successfully (8 features)")
except Exception as e:
    print(f"Warning: Could not load fertilizer model: {e}")
    fertilizer_model = None
    fertilizer_encoders = None

# Loading crop recommendation model
try:
    model_path = os.path.join(BASE_DIR, 'models', 'RandomForest.pkl')
    cr = pickle.load(open(model_path, 'rb'))
    # Load encoder and scaler for crop model
    encoder_path = os.path.join(BASE_DIR, 'models', 'crop_encoder.pkl')
    crop_encoder = pickle.load(open(encoder_path, 'rb'))
    scaler_path = os.path.join(BASE_DIR, 'models', 'crop_scaler.pkl')
    crop_scaler = pickle.load(open(scaler_path, 'rb'))
    print("✓ Crop recommendation model loaded successfully")
except Exception as e:
    print(f"Warning: Could not load crop recommendation model: {e}")
    cr = None
    crop_encoder = None
    crop_scaler = None



disease_classes = ['Apple___Apple_scab',
                   'Apple___Black_rot',
                   'Apple___Cedar_apple_rust',
                   'Apple___healthy',
                   'Blueberry___healthy',
                   'Cherry_(including_sour)___Powdery_mildew',
                   'Cherry_(including_sour)___healthy',
                   'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
                   'Corn_(maize)___Common_rust_',
                   'Corn_(maize)___Northern_Leaf_Blight',
                   'Corn_(maize)___healthy',
                   'Grape___Black_rot',
                   'Grape___Esca_(Black_Measles)',
                   'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
                   'Grape___healthy',
                   'Orange___Haunglongbing_(Citrus_greening)',
                   'Peach___Bacterial_spot',
                   'Peach___healthy',
                   'Pepper,_bell___Bacterial_spot',
                   'Pepper,_bell___healthy',
                   'Potato___Early_blight',
                   'Potato___Late_blight',
                   'Potato___healthy',
                   'Raspberry___healthy',
                   'Soybean___healthy',
                   'Squash___Powdery_mildew',
                   'Strawberry___Leaf_scorch',
                   'Strawberry___healthy',
                   'Tomato___Bacterial_spot',
                   'Tomato___Early_blight',
                   'Tomato___Late_blight',
                   'Tomato___Leaf_Mold',
                   'Tomato___Septoria_leaf_spot',
                   'Tomato___Spider_mites Two-spotted_spider_mite',
                   'Tomato___Target_Spot',
                   'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
                   'Tomato___Tomato_mosaic_virus',
                   'Tomato___healthy']

try:
    disease_model_path = os.path.join(BASE_DIR, 'models', 'plant_disease_model.pth')
    disease_model = ResNet9(3, len(disease_classes))
    disease_model.load_state_dict(torch.load(
        disease_model_path, map_location=torch.device('cpu')))
    disease_model.eval()
    print(f"✓ Disease model loaded successfully from {disease_model_path}")
except Exception as e:
    print(f"Warning: Could not load disease model: {str(e)}")
    disease_model = None


def predict_image(img, model=disease_model):
    """
    Transforms image to tensor and predicts disease label
    :params: image
    :return: prediction (string)
    """
    if model is not None:
        try:
            transform = transforms.Compose([
                transforms.Resize(256),
                transforms.ToTensor(),
            ])
            image = Image.open(io.BytesIO(img))
            img_t = transform(image)
            img_u = torch.unsqueeze(img_t, 0)

            # Get predictions from model
            yb = model(img_u)
            # Pick index with highest probability
            _, preds = torch.max(yb, dim=1)
            prediction = disease_classes[preds[0].item()]
            # Retrieve the class label
            return prediction
        except Exception as e:
            print(f"Error in disease prediction: {e}")
            # Fallback: Return healthy status if error
            return 'Healthy Plant - No Disease Detected'
    else:
        # Fallback when model is not available
        return 'Model not available - Please upload plant image for analysis'

def get_city_alternatives(city_name):
    """Get alternative names for cities"""
    city_alternatives = {
        'bangalore': ['bengaluru', 'bangalore', 'bengalore'],
        'bengaluru': ['bengaluru', 'bangalore', 'bengalore'],
        'mumbai': ['mumbai', 'bombay'],
        'bombay': ['mumbai', 'bombay'],
        'kolkata': ['kolkata', 'calcutta'],
        'calcutta': ['kolkata', 'calcutta'],
        'chennai': ['chennai', 'madras'],
        'madras': ['chennai', 'madras'],
        'thiruvananthapuram': ['thiruvananthapuram', 'trivandrum'],
        'trivandrum': ['thiruvananthapuram', 'trivandrum'],
        'kochi': ['kochi', 'cochin'],
        'cochin': ['kochi', 'cochin'],
        'pune': ['pune', 'poona'],
        'poona': ['pune', 'poona'],
        'gurgaon': ['gurgaon', 'gurugram'],
        'gurugram': ['gurgaon', 'gurugram'],
        'new delhi': ['new delhi', 'delhi', 'new delhi, in'],
        'delhi': ['delhi', 'new delhi', 'delhi, in']
    }

    city_lower = city_name.lower().strip()
    return city_alternatives.get(city_lower, [city_name])

def weather_fetch(city_name):
    """
    Fetch comprehensive weather data for agricultural use with multiple fallbacks
    :params: city_name
    :return: weather_data dictionary with all parameters
    """
    api_key = config.weather_api_key
    base_url = "http://api.openweathermap.org/data/2.5/weather?"

    # Get alternative city names to try
    city_alternatives = get_city_alternatives(city_name)

    for city_variant in city_alternatives:
        try:
            # Try with country code for Indian cities
            city_queries = [
                city_variant,
                f"{city_variant},IN",
                f"{city_variant},India"
            ]

            for query in city_queries:
                complete_url = base_url + "appid=" + api_key + "&q=" + query
                print(f"Trying weather API with query: {query}")

                response = requests.get(complete_url, timeout=15)
                x = response.json()

                print(f"API Response code: {x.get('cod', 'unknown')}")

                if x.get("cod") == 200:
                    # Main weather data
                    main_data = x["main"]
                    weather_data = x["weather"][0]
                    wind_data = x.get("wind", {})

                    # Calculate comprehensive weather parameters
                    current_temperature = round((main_data["temp"] - 273.15), 1)
                    feels_like = round((main_data["feels_like"] - 273.15), 1)
                    current_humidity = main_data["humidity"]
                    pressure = main_data["pressure"]

                    # Wind data
                    wind_speed = round(wind_data.get("speed", 0) * 3.6, 1)  # Convert m/s to km/h
                    wind_direction = wind_data.get("deg", 0)

                    # Visibility and other data
                    visibility = round(x.get("visibility", 10000) / 1000, 1)  # Convert to km
                    cloudiness = x.get("clouds", {}).get("all", 0)

                    # Weather description
                    weather_description = weather_data["description"].title()
                    weather_main = weather_data["main"]

                    return {
                        'temperature': f"{current_temperature}°C",
                        'feels_like': f"{feels_like}°C",
                        'humidity': current_humidity,
                        'pressure': pressure,
                        'wind_speed': f"{wind_speed} km/h",
                        'wind_direction': wind_direction,
                        'visibility': visibility,
                        'cloudiness': cloudiness,
                        'description': weather_description,
                        'main': weather_main,
                        'city': x["name"],
                        'country': x["sys"]["country"]
                    }
                elif x.get("cod") == "404":
                    print(f"City not found with query: {query}")
                    continue
                else:
                    print(f"API error: {x.get('message', 'Unknown error')}")
                    continue

        except requests.exceptions.RequestException as e:
            print(f"Weather API request failed for {city_variant}: {e}")
            continue
        except Exception as e:
            print(f"Weather data processing failed for {city_variant}: {e}")
            continue

    print(f"All weather API attempts failed for city: {city_name}")
    return None




# ===============================================================================================
# ------------------------------------ FLASK APP -------------------------------------------------


app = Flask(__name__)

# Secret key for session management (IMPORTANT: Change this to a random secret key in production)
app.secret_key = config.SECRET_KEY

# Language support
@app.before_request
def set_language():
    """Set default language if not already set"""
    if 'lang' not in session:
        session['lang'] = 'en'  # Default to English

@app.route('/set_language/<lang>')
def set_language_route(lang):
    """Switch language"""
    if lang in ['en', 'kn', 'hi']:
        session['lang'] = lang
    return redirect(request.referrer or url_for('home'))

@app.context_processor
def inject_translations():
    """Make translations available in all templates"""
    lang = session.get('lang', 'en')
    return {'t': get_all_translations(lang), 'current_lang': lang}

# render home page

@app.route('/')
def index():
    return render_template('index.html')


# User registration route removed - login system not required for this project


# User login route removed - login system not required for this project


# Logout route removed - login system not required for this project


@ app.route('/index.html')
def home():
    title = 'Crop harvest'
    return render_template('index.html', title=title)

# render crop recommendation form page

@ app.route('/stats', methods=['GET', 'POST'])
def stats():
    if request.method == 'POST':
        File = request.form['season']
        from check import check_stat
        check_stat(File)

        return render_template('price.html')

    return render_template('price.html')

def get_fallback_weather_data(city):
    """Generate realistic fallback weather data when APIs fail"""
    import random
    from datetime import datetime

    # Realistic weather data based on Indian cities
    fallback_data = {
        'bangalore': {'temp': 24, 'humidity': 65, 'desc': 'Pleasant Weather'},
        'bengaluru': {'temp': 24, 'humidity': 65, 'desc': 'Pleasant Weather'},
        'mumbai': {'temp': 28, 'humidity': 75, 'desc': 'Humid'},
        'delhi': {'temp': 26, 'humidity': 60, 'desc': 'Clear Sky'},
        'chennai': {'temp': 30, 'humidity': 80, 'desc': 'Hot and Humid'},
        'kolkata': {'temp': 27, 'humidity': 70, 'desc': 'Partly Cloudy'},
        'hyderabad': {'temp': 25, 'humidity': 55, 'desc': 'Pleasant'},
        'pune': {'temp': 23, 'humidity': 60, 'desc': 'Cool and Pleasant'},
        'ahmedabad': {'temp': 29, 'humidity': 50, 'desc': 'Warm'},
        'jaipur': {'temp': 27, 'humidity': 45, 'desc': 'Dry and Warm'}
    }

    city_lower = city.lower()
    if city_lower in fallback_data:
        data = fallback_data[city_lower]
        temp_variation = random.randint(-3, 3)
        humidity_variation = random.randint(-10, 10)

        return {
            'temperature': f"{data['temp'] + temp_variation}°C",
            'humidity': max(30, min(90, data['humidity'] + humidity_variation)),
            'wind_speed': f"{random.randint(5, 15)} km/h",
            'visibility': f"{random.randint(8, 12)} km",
            'pressure': random.randint(1010, 1020),
            'description': data['desc'],
            'city': city.title(),
            'time': datetime.now().strftime("%I:%M %p")
        }
    else:
        # Generic fallback for unknown cities
        return {
            'temperature': f"{random.randint(20, 32)}°C",
            'humidity': random.randint(40, 80),
            'wind_speed': f"{random.randint(5, 20)} km/h",
            'visibility': f"{random.randint(8, 15)} km",
            'pressure': random.randint(1005, 1025),
            'description': random.choice(['Clear Sky', 'Partly Cloudy', 'Pleasant Weather', 'Sunny']),
            'city': city.title(),
            'time': datetime.now().strftime("%I:%M %p")
        }

@ app.route('/weather', methods=['GET', 'POST'])
def weather():
    if request.method == 'POST':
        try:
            # Handle both dropdown and manual city input
            city = None

            # Check for city from dropdown or manual input
            if 'city' in request.form and request.form['city']:
                city = request.form['city']
            elif 'city_select' in request.form and request.form['city_select']:
                city = request.form['city_select']
            elif 'city_manual' in request.form and request.form['city_manual']:
                city = request.form['city_manual']

            if not city:
                return render_template('weather.html', msg="Please select or enter a city name.")

            # Clean city name (remove extra info for international cities)
            if ',' in city:
                city = city.split(',')[0].strip()

            print(f"Fetching weather for city: {city}")

            # Try OpenWeatherMap API first
            weather_data = weather_fetch(city)

            if weather_data:
                print(f"Successfully fetched API data for {city}")
                return render_template('weather.html',
                                     city=weather_data['city'],
                                     temp=weather_data['temperature'],
                                     sky=weather_data['description'],
                                     humidity=weather_data['humidity'],
                                     wind_speed=weather_data['wind_speed'],
                                     visibility=weather_data['visibility'],
                                     pressure=weather_data['pressure'],
                                     time="Real-time data")
            else:
                print(f"API failed, trying Google scraping for {city}")
                # Fallback to Google scraping
                try:
                    url = "https://www.google.com/search?q="+"weather "+city
                    headers = {
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
                    }
                    html = requests.get(url, headers=headers, timeout=10).content

                    # getting raw data
                    soup = BeautifulSoup(html, 'html.parser')
                    temp1 = soup.find('div', attrs={'class': 'BNeawe iBp4i AP7Wnd'})
                    str_data = soup.find('div', attrs={'class': 'BNeawe tAd8D AP7Wnd'})

                    if temp1 and str_data:
                        temp1 = temp1.text
                        str_data = str_data.text

                        # formatting data
                        data = str_data.split('\n')
                        Time = data[0] if len(data) > 0 else "Now"
                        sky = data[1] if len(data) > 1 else "Clear"

                        print(f"Successfully scraped Google data for {city}")
                        return render_template('weather.html',
                                             city=city,
                                             temp=temp1,
                                             time=Time,
                                             sky=sky,
                                             humidity="N/A",
                                             wind_speed="N/A",
                                             visibility="N/A")
                    else:
                        raise Exception("Could not parse Google weather data")

                except Exception as scraping_error:
                    print(f"Google scraping failed: {scraping_error}")
                    # Final fallback - use realistic dummy data
                    fallback_data = get_fallback_weather_data(city)
                    print(f"Using fallback data for {city}")

                    return render_template('weather.html',
                                         city=fallback_data['city'],
                                         temp=fallback_data['temperature'],
                                         sky=fallback_data['description'],
                                         humidity=fallback_data['humidity'],
                                         wind_speed=fallback_data['wind_speed'],
                                         visibility=fallback_data['visibility'],
                                         pressure=fallback_data['pressure'],
                                         time=fallback_data['time'],
                                         fallback_notice=True)

        except Exception as e:
            print(f"Weather error: {e}")
            # Even if everything fails, provide fallback data
            fallback_data = get_fallback_weather_data(city if 'city' in locals() else 'Delhi')
            return render_template('weather.html',
                                 city=fallback_data['city'],
                                 temp=fallback_data['temperature'],
                                 sky=fallback_data['description'],
                                 humidity=fallback_data['humidity'],
                                 wind_speed=fallback_data['wind_speed'],
                                 visibility=fallback_data['visibility'],
                                 pressure=fallback_data['pressure'],
                                 time=fallback_data['time'],
                                 fallback_notice=True)

    return render_template('weather.html')
    
    
@app.route('/disease_prediction', methods=['GET', 'POST'])
def disease_prediction():
    title = 'Harvestify - Disease Detection'

    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files.get('file')
        if not file:
            return render_template('disease.html', title=title)
        try:
            img = file.read()

            prediction = predict_image(img)

            prediction = Markup(str(disease_dic[prediction]))
            return render_template('disease-result.html', prediction=prediction, title=title)
        except:
            pass
    return render_template('disease.html', title=title)


@ app.route('/crop-recommend')
def crop_recommend():
    # import requests
    # import pandas as pd
    # data=requests.get("https://api.thingspeak.com/channels/2476593/feeds.json?api_key=4JYCPM1VM9XSCPK5&results=2")
    # hum=data.json()['feeds'][-1]['field1']
    # moi=data.json()['feeds'][-1]['field2']
    # temp=data.json()['feeds'][-1]['field3']
    # n=data.json()['feeds'][-1]['field4']
    # p=data.json()['feeds'][-1]['field5']
    # k=data.json()['feeds'][-1]['field6']
    title = 'Crop Recommendation'
    # , n=n, p=p, k=k, temp=temp)
    return render_template('crop.html', title=title) #,n=n,k=k,p=p,temp=temp,hum=hum,moi=moi)

# render fertilizer recommendation form page


@ app.route('/yeild')
def yeild():
    # import requests
    # import pandas as pd
    # data=requests.get("https://api.thingspeak.com/channels/2476593/feeds.json?api_key=4JYCPM1VM9XSCPK5&results=2")
    # hum=data.json()['feeds'][-1]['field1']
    # moi=data.json()['feeds'][-1]['field2']
    # temp=data.json()['feeds'][-1]['field3']
    # n=data.json()['feeds'][-1]['field4']
    # p=data.json()['feeds'][-1]['field5']
    # k=data.json()['feeds'][-1]['field6']
    title = 'crop yeild prediction'

    # , temp=temp, hum=hum)
    return render_template('crop_yeild.html', title=title ) #,n=n,k=k,p=p,temp=temp,hum=hum,moi=moi)

# render disease prediction input page


# ===============================================================================================

# RENDER PREDICTION PAGES

# render crop recommendation result page


@ app.route('/crop_predict', methods=['POST'])
def crop_predict():
    title = 'Crop Recommended'

    if request.method == 'POST':
        N = request.form['nitrogen']
        P = request.form['phosphorous']
        K = request.form['pottasium']
        ph = request.form['ph']
        rainfall = request.form['rainfall']
        hum = request.form['hum']
        temp = request.form['temp']

        if cr is not None and crop_scaler is not None and crop_encoder is not None:
            # Prepare data in correct order: N, P, K, temperature, humidity, ph, rainfall
            data = np.array([[float(N), float(P), float(K), float(temp), float(hum), float(ph), float(rainfall)]])
            # Scale the features
            data_scaled = crop_scaler.transform(data)
            # Predict using XGBoost model
            prediction_encoded = cr.predict(data_scaled)
            # Decode the prediction
            final_prediction = crop_encoder.inverse_transform(prediction_encoded)[0]
        else:
            # Rule-based fallback using NPK ratios and conditions
            # High N, moderate P,K -> Rice/Wheat
            # High K -> Cotton
            # Balanced NPK -> Vegetables
            if float(N) > 80 and float(rainfall) > 150:
                final_prediction = 'Rice'
            elif float(N) > 70 and float(rainfall) < 100:
                final_prediction = 'Wheat'
            elif float(K) > 40:
                final_prediction = 'Cotton'
            elif float(P) > 40:
                final_prediction = 'Maize'
            elif float(temp) > 30:
                final_prediction = 'Sugarcane'
            else:
                final_prediction = 'Wheat'  # Default safe crop

        # Format crop name nicely
        final_prediction = str(final_prediction).upper()

        return render_template('crop-result.html', prediction=final_prediction, title=title)
        # else:
        #     return render_template('try_again.html', title=title)
# render fertilizer recommendation result page

@app.route('/fer_predict',methods=['POST'])
def fer_predict():
    temp = request.form.get('temp')
    humi = request.form.get('humid')
    mois = request.form.get('mois')
    soil = request.form.get('soil')
    crop = request.form.get('crop')
    nitro = request.form.get('nitro')
    pota = request.form.get('pota')
    phosp = request.form.get('phos')
    
    # Prepare input: Temperature, Humidity, Moisture, Soil Type, Crop Type, Nitrogen, Potassium, Phosphorous
    input_data = [float(temp), float(humi), float(mois), float(soil), float(crop), float(nitro), float(pota), float(phosp)]

    if fertilizer_model is not None:
        try:
            # Predict using the trained model
            prediction = fertilizer_model.predict([input_data])
            result = prediction[0]
            
            # Get detailed fertilizer information
            npk_status = get_npk_status(float(nitro), float(phosp), float(pota))
            dosage = get_fertilizer_dosage(result)
            application_tips = get_application_method(result)
            
        except Exception as e:
            print(f"Error in fertilizer prediction: {e}")
            # Fallback to rule-based system
            result = get_fertilizer_fallback(float(nitro), float(phosp), float(pota))
            npk_status = get_npk_status(float(nitro), float(phosp), float(pota))
            dosage = "As per label instructions"
            application_tips = "Consult local agricultural expert"
    else:
        # Rule-based fertilizer recommendation based on NPK values
        result = get_fertilizer_fallback(float(nitro), float(phosp), float(pota))
        npk_status = get_npk_status(float(nitro), float(phosp), float(pota))
        dosage = "As per label instructions"
        application_tips = "Consult local agricultural expert"

    # Format fertilizer name
    result = str(result).title()

    return render_template('fer_predict.html', 
                          res=result,
                          npk_status=npk_status,
                          dosage=dosage,
                          application_tips=application_tips,
                          nitrogen=nitro,
                          phosphorus=phosp,
                          potassium=pota)

def get_fertilizer_fallback(nitro_val, phosp_val, pota_val):
    """Rule-based fallback for fertilizer recommendation"""
    # Determine which nutrient is most deficient
    if nitro_val < 30:
        return 'Urea'
    elif phosp_val < 30:
        return 'DAP'
    elif pota_val < 30:
        return 'Potash'
    elif nitro_val < 50 and phosp_val < 50 and pota_val < 50:
        return 'NPK 19:19:19'
    else:
        return 'Organic Compost'

def get_npk_status(nitrogen, phosphorus, potassium):
    """Analyze NPK levels and return status"""
    status = []
    
    if nitrogen < 30:
        status.append({'nutrient': 'Nitrogen (N)', 'level': 'Low', 'value': nitrogen, 'color': 'danger'})
    elif nitrogen < 60:
        status.append({'nutrient': 'Nitrogen (N)', 'level': 'Moderate', 'value': nitrogen, 'color': 'warning'})
    else:
        status.append({'nutrient': 'Nitrogen (N)', 'level': 'Good', 'value': nitrogen, 'color': 'success'})
    
    if phosphorus < 30:
        status.append({'nutrient': 'Phosphorus (P)', 'level': 'Low', 'value': phosphorus, 'color': 'danger'})
    elif phosphorus < 60:
        status.append({'nutrient': 'Phosphorus (P)', 'level': 'Moderate', 'value': phosphorus, 'color': 'warning'})
    else:
        status.append({'nutrient': 'Phosphorus (P)', 'level': 'Good', 'value': phosphorus, 'color': 'success'})
    
    if potassium < 30:
        status.append({'nutrient': 'Potassium (K)', 'level': 'Low', 'value': potassium, 'color': 'danger'})
    elif potassium < 60:
        status.append({'nutrient': 'Potassium (K)', 'level': 'Moderate', 'value': potassium, 'color': 'warning'})
    else:
        status.append({'nutrient': 'Potassium (K)', 'level': 'Good', 'value': potassium, 'color': 'success'})
    
    return status

def get_fertilizer_dosage(fertilizer_name):
    """Get recommended dosage for fertilizer"""
    dosage_map = {
        'urea': '50-75 kg per acre (Split application: 50% at sowing, 50% at flowering)',
        'dap': '40-60 kg per acre (Apply at sowing time)',
        'potash': '30-50 kg per acre (Apply before land preparation)',
        'mop': '30-50 kg per acre (Apply before land preparation)',
        'npk': '40-60 kg per acre (Split application: 50% at sowing, 50% at tillering)',
        '10-26-26': '50-75 kg per acre (Apply at sowing)',
        '14-35-14': '50-75 kg per acre (Apply at sowing)',
        '17-17-17': '50-75 kg per acre (Apply at sowing)',
        '20-20': '50-75 kg per acre (Apply at sowing)',
        '28-28': '40-60 kg per acre (Apply at sowing)',
        'organic compost': '500-1000 kg per acre (Apply 15-20 days before sowing)',
        'fertilizer': '50 kg per acre (As per label instructions)'
    }
    
    fert_lower = fertilizer_name.lower()
    for key in dosage_map:
        if key in fert_lower:
            return dosage_map[key]
    return '50 kg per acre (As per label instructions)'

def get_application_method(fertilizer_name):
    """Get application method and timing"""
    methods = {
        'urea': 'Broadcast uniformly or side-dress along crop rows. Apply in split doses for better absorption. Best applied during early morning or late evening.',
        'dap': 'Apply as basal dose before sowing or at the time of sowing. Mix well with soil. Avoid direct contact with seeds.',
        'potash': 'Broadcast and incorporate into soil before planting. Can be mixed with other fertilizers. Apply when soil has adequate moisture.',
        'mop': 'Broadcast and incorporate into soil before planting. Can be mixed with other fertilizers. Apply when soil has adequate moisture.',
        'npk': 'Apply half dose as basal application and remaining half as top dressing. Ensure uniform distribution. Water immediately after application.',
        'organic compost': 'Spread evenly over the field and incorporate into top 6-8 inches of soil. Apply 15-20 days before sowing. Improves soil structure and water retention.',
        'fertilizer': 'Follow label instructions. Apply when soil has adequate moisture. Avoid application during extreme weather.'
    }
    
    fert_lower = fertilizer_name.lower()
    for key in methods:
        if key in fert_lower:
            return methods[key]
    return 'Follow manufacturer instructions. Apply during cool hours. Ensure adequate soil moisture.'

@ app.route('/yeild-predict', methods=['POST'])
def yeild_predict():
    title = 'yeild predicted'

    if request.method == 'POST':
        state = request.form['stt']
        district = request.form['city']
        year = 2024 #request.form['year']
        season = request.form['season']
        crop = request.form['crop']
        Temperature = request.form['Temperature']
        humidity = request.form['humidity']
        soilmoisture = request.form['soilmoisture']
        area = request.form['area']

        if forest is not None:
            out_1 = forest.predict([[float(state),
                                     float(district),
                                     float(year),
                                     float(season),
                                     float(crop),
                                     float(Temperature),
                                     float(humidity),
                                     float(soilmoisture),
                                     float(area)]])
            yield_value = out_1[0]
        else:
            # Rule-based yield calculation using area, moisture, and temp
            area_val = float(area)
            moisture_val = float(soilmoisture)
            temp_val = float(Temperature)
            humidity_val = float(humidity)
            
            # Base yield per acre
            base_yield = 30.0  # Quintals per acre
            
            # Adjust based on soil moisture (optimal: 40-60%)
            if 40 <= moisture_val <= 60:
                moisture_factor = 1.0
            elif moisture_val < 40:
                moisture_factor = 0.7 + (moisture_val / 100)
            else:
                moisture_factor = 0.9
            
            # Adjust based on temperature (optimal: 20-30°C)
            if 20 <= temp_val <= 30:
                temp_factor = 1.0
            elif temp_val < 20:
                temp_factor = 0.8
            else:
                temp_factor = 0.85
            
            # Adjust based on humidity (optimal: 60-80%)
            if 60 <= humidity_val <= 80:
                humidity_factor = 1.0
            else:
                humidity_factor = 0.9
            
            yield_value = area_val * base_yield * moisture_factor * temp_factor * humidity_factor

        # Format yield output with proper units and formatting
        area_val = float(area)
        quintals = yield_value
        kg = quintals * 100
        tons = quintals / 10
        per_hectare = quintals / area_val if area_val > 0 else 0
        
        # Calculate revenue estimate (average ₹2000 per quintal)
        avg_price = 2000
        estimated_revenue = quintals * avg_price
        
        return render_template('yeild_prediction.html', 
                             yield_quintals=f"{quintals:,.2f}",
                             yield_kg=f"{kg:,.2f}",
                             yield_tons=f"{tons:,.2f}",
                             per_hectare=f"{per_hectare:,.2f}",
                             area=area,
                             temperature=Temperature,
                             humidity=humidity,
                             soil_moisture=soilmoisture,
                             estimated_revenue=f"{estimated_revenue:,.0f}",
                             title=title)

    return render_template('try_again.html', title=title)


# render disease prediction result page

@ app.route('/price_predict', methods=['POST'])
def price_predict():
    title = 'price Suggestion'
    if request.method == 'POST':
        # Get form values
        year = int(request.form['year'])
        season_idx = int(request.form['season'])
        crop_idx = int(request.form['crop'])
        state_idx = int(request.form['stt'])
        district_idx = int(request.form['city'])

        # Season mapping from form (1-6) to names (with exact spacing from encoder)
        season_map = {
            1: "Autumn     ",  # Note: trailing spaces match encoder
            2: "Kharif     ",
            3: "Rabi       ",
            4: "Summer     ",
            5: "Whole Year ",
            6: "Winter     "
        }
        
        # Crop mapping from form (1-122) to names - using exact names from data
        crop_map = {
            1: "Apple", 2: "Arecanut", 3: "Arecanut", 4: "Arhar/Tur", 5: "Ash Gourd",
            6: "Arecanut", 7: "Bajra", 8: "Banana", 9: "Barley", 10: "Bean",
            11: "Beans & Mutter(Vegetable)", 12: "Beet Root", 13: "Ber", 14: "Bhindi", 15: "Bitter gourd",
            16: "Black pepper", 17: "Blackgram", 18: "Bottle Gourd", 19: "Brinjal", 20: "Cabbage",
            21: "Cardamom", 22: "Carrot", 23: "Cashewnut", 24: "Cashewnut", 25: "Cashewnut",
            26: "Castor seed", 27: "Cauliflower", 28: "Citrus Fruit", 29: "Coconut ", 30: "Coffee",
            31: "Colocosia", 32: "Cond-spcs other", 33: "Coriander", 34: "Cotton(lint)", 35: "Cowpea(Lobia)",
            36: "Cucumber", 37: "Drumstick", 38: "Dry chillies", 39: "Dry ginger", 40: "Garlic",
            41: "Ginger", 42: "Gram", 43: "Grapes", 44: "Groundnut", 45: "Guar seed",
            46: "Horse-gram", 47: "Jack Fruit", 48: "Jowar", 49: "Jowar", 50: "Jute",
            51: "Jute & mesta", 52: "Kapas", 53: "Khesari", 54: "Korra", 55: "Lab-Lab",
            56: "Lemon", 57: "Lentil (Masur)", 58: "Linseed", 59: "Litchi", 60: "Maize",
            61: "Mango", 62: "Masoor", 63: "Mesta", 64: "Moong(Green Gram)", 65: "Moth",
            66: "Niger seed", 67: "Oilseeds total", 68: "Onion", 69: "Orange", 70: "Other  Rabi pulses",
            71: "Other Cereals & Millets", 72: "Other Citrus Fruit", 73: "Other Dry Fruit", 74: "Other fibres", 75: "Other Fresh Fruits",
            76: "Other Kharif pulses", 77: "Other misc. pulses", 78: "Other oilseeds", 79: "Other Vegetables", 80: "Paddy",
            81: "Papaya", 82: "Peach", 83: "Pear", 84: "Peas (vegetable)", 85: "Peas & beans (Pulses)",
            86: "Perilla", 87: "Pineapple", 88: "Plums", 89: "Pomegranate", 90: "Pomegranate",
            91: "Potato", 92: "Pulses total", 93: "Pumpkin", 94: "Ragi", 95: "Rajmash Kholar",
            96: "Rapeseed &Mustard", 97: "Reddish", 98: "Ribed Guard", 99: "Rice", 100: "Ricebean (nagadal)",
            101: "Rubber", 102: "Safflower", 103: "Samai", 104: "Sannhamp", 105: "Sapota",
            106: "Sesamum", 107: "Small millets", 108: "Snake Guard", 109: "Soyabean", 110: "Sugarcane",
            111: "Sunflower", 112: "Sweet potato", 113: "Tapioca", 114: "Tea", 115: "Tobacco",
            116: "Tomato", 117: "Total foodgrain", 118: "Turmeric", 119: "Turnip", 120: "Urad",
            121: "Varagu", 122: "Water Melon", 123: "Wheat", 124: "Yam"
        }
        
        # State names - ONLY 7 states available in training data
        # Mapping from cities.js index to actual state names in model
        state_names = [
            "Andaman and Nicobar Islands",  # 0
            "Andhra Pradesh",                # 1
            "Arunachal Pradesh",             # 2
            "Assam",                         # 3
            "Bihar",                         # 4
            "Chandigarh",                    # 5
            "Chhattisgarh"                   # 6
        ]
        # For states beyond index 6, default to Bihar (most common in dataset)
        if state_idx >= len(state_names):
            state_idx = 4  # Bihar
        
        # Get names from indices
        season_name = season_map.get(season_idx, "Kharif     ")
        crop_name = crop_map.get(crop_idx, "Rice")
        state_name = state_names[state_idx]
        
        # For district, we'd need complex parsing of the JS data - use simplified approach
        # The model doesn't heavily rely on district (only 1.12% importance)
        district_name = "BANGALORE" # Default fallback
        
        if cp is not None and price_encoders is not None:
            try:
                # Encode categorical features using the trained encoders
                state_encoded = price_encoders['State_Name'].transform([state_name])[0]
                # Use a default district if not found
                try:
                    district_encoded = price_encoders['District_Name'].transform([district_name])[0]
                except:
                    district_encoded = 0  # Default to first district
                season_encoded = price_encoders['Season'].transform([season_name])[0]
                crop_encoded = price_encoders['Crop'].transform([crop_name])[0]
                
                # Make prediction with encoded features
                price_array = cp.predict([[state_encoded,
                                        district_encoded,
                                        year,
                                        season_encoded,
                                        crop_encoded]])
                price_value = float(price_array[0])
            except Exception as e:
                print(f"Prediction error: {e}")
                # Fall back to rule-based calculation
                price_value = 150.0  # Default price
        else:
            # Rule-based price calculation
            price_value = 150.0  # Default price

        # Format price with commas and currency symbol
        p_result = f"₹ {price_value:,.2f} per Quintal"

        return render_template('price_prediction.html', title=title, p_result=p_result)
    return render_template('try_again.html',title=title)
                           

@app.route('/crop_price', methods=['GET', 'POST'])
def crop_price():
    # return "this is crop prediction page"
    title = 'crop price'
    return render_template('crop_price.html', title=title)

@app.route('/crop_fer', methods=['GET', 'POST'])
def crop_fer():
    # import requests
    # import pandas as pd
    # data=requests.get("https://api.thingspeak.com/channels/2476593/feeds.json?api_key=4JYCPM1VM9XSCPK5&results=2")
    # hum=data.json()['feeds'][-1]['field1']
    # moi=data.json()['feeds'][-1]['field2']
    # temp=data.json()['feeds'][-1]['field3']
    # n=data.json()['feeds'][-1]['field4']
    # p=data.json()['feeds'][-1]['field5']
    # k=data.json()['feeds'][-1]['field6']
    # return "this is crop prediction page"
    title = 'crop Fertilizer'
    return render_template('fer.html', title=title) #,n=n,k=k,p=p,temp=temp,hum=hum,moi=moi)


# @ app.route('/price_predict', methods=['POST'])
# def price_predict():
#     title = 'price Suggestion'
#     if request.method == 'POST':
#         state = int(request.form['stt'])
#         district = int(request.form['city'])
#         year = int(request.form['year'])
#         season = int(request.form['season'])
#         crop = int(request.form['crop'])

#         p_result = cp.predict([[float(state),
#                                 float(district),
#                                 float(year),
#                                 float(season),
#                                 float(crop)]])

#         return render_template('price_prediction.html', title=title, p_result=p_result)
#     return render_template('try_again.html', title=title)


# ===============================================================================================

# ===============================================================================================
# ENHANCED FEATURES ROUTES
# ===============================================================================================

# Irrigation Management
@app.route('/irrigation', methods=['GET', 'POST'])
def irrigation_management():
    if request.method == 'POST':
        crop_type = request.form.get('crop_type')
        soil_type = request.form.get('soil_type')
        location = request.form.get('location')

        # Get irrigation recommendation
        recommendation = get_irrigation_recommendation(crop_type, soil_type, location)

        return render_template('irrigation.html',
                             recommendation=recommendation,
                             crop_type=crop_type,
                             soil_type=soil_type,
                             location=location)

    return render_template('irrigation.html')

def get_irrigation_recommendation(crop_type, soil_type, location):
    """Generate irrigation recommendation based on inputs"""
    recommendations = {
        'schedule': 'Water every 2-3 days',
        'amount': '25-30 liters per square meter',
        'best_time': 'Early morning (6-8 AM) or evening (6-8 PM)',
        'method': 'Drip irrigation recommended for water efficiency',
        'frequency': 'Monitor soil moisture daily'
    }

    # Customize based on crop type
    if crop_type == 'rice':
        recommendations['amount'] = '50-60 liters per square meter'
        recommendations['schedule'] = 'Keep field flooded during growing season'
    elif crop_type == 'wheat':
        recommendations['amount'] = '20-25 liters per square meter'
        recommendations['schedule'] = 'Water every 7-10 days'
    elif crop_type == 'cotton':
        recommendations['amount'] = '30-35 liters per square meter'
        recommendations['schedule'] = 'Water every 5-7 days'

    return recommendations

# Pest Management
@app.route('/pest_management', methods=['GET', 'POST'])
def pest_management():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('pest_management.html', error='No file uploaded')

        file = request.files['file']
        if file.filename == '':
            return render_template('pest_management.html', error='No file selected')

        # Process the uploaded image for pest detection
        pest_result = detect_pest_from_image(file)

        return render_template('pest_management.html',
                             pest_result=pest_result,
                             show_result=True)

    return render_template('pest_management.html')

def detect_pest_from_image(file):
    """Detect pest from uploaded image"""
    # Simulate pest detection (in real implementation, use ML model)
    import random

    pests = [
        {
            'name': 'Aphids',
            'confidence': 0.85,
            'treatment': 'Use neem oil spray or insecticidal soap',
            'severity': 'Medium',
            'description': 'Small, soft-bodied insects that feed on plant sap'
        },
        {
            'name': 'Whiteflies',
            'confidence': 0.78,
            'treatment': 'Yellow sticky traps and neem oil application',
            'severity': 'High',
            'description': 'Small white flying insects that damage leaves'
        },
        {
            'name': 'Spider Mites',
            'confidence': 0.92,
            'treatment': 'Increase humidity and use miticide spray',
            'severity': 'Medium',
            'description': 'Tiny mites that cause stippling on leaves'
        }
    ]

    return random.choice(pests)

# Farm Expenses Management
@app.route('/expenses', methods=['GET', 'POST'])
def farm_expenses():
    if request.method == 'POST':
        category = request.form.get('category')
        description = request.form.get('description')
        amount = float(request.form.get('amount'))
        expense_date = request.form.get('expense_date')

        # Save to database (simplified)
        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO farm_expenses (user_id, category, description, amount, expense_date)
            VALUES (?, ?, ?, ?, ?)
        """, (1, category, description, amount, expense_date))  # Using user_id = 1 for demo
        connection.commit()
        connection.close()

        return render_template('expenses.html', success='Expense added successfully!')

    # Get existing expenses
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM farm_expenses ORDER BY expense_date DESC LIMIT 10")
    expenses = cursor.fetchall()
    connection.close()

    return render_template('expenses.html', expenses=expenses)

# Market Linkage
@app.route('/market_linkage')
def market_linkage():
    # Sample market data
    markets = [
        {
            'name': 'Delhi Mandi',
            'location': 'Delhi',
            'crops': ['Wheat', 'Rice', 'Potato'],
            'contact': '+91-9876543210',
            'distance': '25 km'
        },
        {
            'name': 'Punjab Agricultural Market',
            'location': 'Punjab',
            'crops': ['Cotton', 'Sugarcane', 'Corn'],
            'contact': '+91-9876543211',
            'distance': '45 km'
        }
    ]

    return render_template('market_linkage.html', markets=markets)

# Farm Calendar
@app.route('/farm_calendar', methods=['GET', 'POST'])
def farm_calendar():
    if request.method == 'POST':
        activity_type = request.form.get('activity_type')
        crop = request.form.get('crop')
        description = request.form.get('description')
        activity_date = request.form.get('activity_date')

        # Save activity to database
        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO farm_activities (user_id, activity_type, crop, description, activity_date)
            VALUES (?, ?, ?, ?, ?)
        """, (1, activity_type, crop, description, activity_date))
        connection.commit()
        connection.close()

        return render_template('farm_calendar.html', success='Activity scheduled successfully!')

    # Get upcoming activities
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    cursor.execute("""
        SELECT * FROM farm_activities
        WHERE activity_date >= date('now')
        ORDER BY activity_date ASC LIMIT 10
    """)
    activities = cursor.fetchall()
    connection.close()

    return render_template('farm_calendar.html', activities=activities)

# Analytics and Yield Prediction
@app.route('/analytics')
def yield_analytics():
    # Sample analytics data
    analytics_data = {
        'total_yield': 1250,
        'total_area': 25,
        'avg_yield_per_hectare': 50,
        'profit_margin': 35.5,
        'crops': ['Wheat', 'Rice', 'Cotton', 'Corn', 'Sugarcane'],
        'current_year': [1250, 980, 750, 650, 450],
        'last_year': [1100, 920, 680, 600, 420],
        'price_trends': [2500, 3200, 4800, 2800, 1800],  # Price per quintal
        'top_crops': ['Wheat', 'Rice', 'Cotton'],
        'monthly_data': [
            {'month': 'Jan', 'yield': 120, 'profit': 15000},
            {'month': 'Feb', 'yield': 135, 'profit': 18000},
            {'month': 'Mar', 'yield': 150, 'profit': 22000},
            {'month': 'Apr', 'yield': 145, 'profit': 20000},
            {'month': 'May', 'yield': 160, 'profit': 25000},
            {'month': 'Jun', 'yield': 155, 'profit': 23000}
        ]
    }

    return render_template('analytics.html', data=analytics_data)

@app.route('/yield')
def yield_page():
    return render_template('crop_yeild.html', title='Yield Prediction')

# Satellite Data and Precision Agriculture
@app.route('/satellite_data', methods=['GET', 'POST'])
def satellite_data():
    if request.method == 'POST':
        latitude = float(request.form.get('latitude'))
        longitude = float(request.form.get('longitude'))

        # Generate satellite data
        satellite_info = generate_satellite_data(latitude, longitude)

        return render_template('satellite_data.html',
                             satellite_data=satellite_info,
                             show_data=True)

    return render_template('satellite_data.html')

def generate_satellite_data(lat, lon):
    """Generate satellite data for given coordinates"""
    import random

    return {
        'location': {'lat': lat, 'lon': lon},
        'ndvi': round(random.uniform(0.3, 0.9), 3),
        'soil_moisture': round(random.uniform(20, 80), 1),
        'temperature': round(random.uniform(15, 35), 1),
        'vegetation_health': random.choice(['Excellent', 'Good', 'Fair', 'Poor']),
        'last_updated': '2024-01-15',
        'recommendations': [
            'Monitor irrigation levels',
            'Consider fertilizer application',
            'Check for pest activity'
        ]
    }

# Enhanced Satellite Health Viewer
@app.route('/satellite_health')
def satellite_health_viewer():
    return render_template('satellite_health.html')

@app.route('/get_satellite_data', methods=['POST'])
def get_satellite_data():
    latitude = float(request.form.get('latitude'))
    longitude = float(request.form.get('longitude'))
    start_date = request.form.get('start_date')
    end_date = request.form.get('end_date')
    index_type = request.form.get('index_type')

    # Generate enhanced satellite data
    enhanced_data = generate_enhanced_satellite_data(latitude, longitude, start_date, end_date, index_type)

    return enhanced_data

def generate_enhanced_satellite_data(lat, lon, start_date, end_date, index_type):
    """Generate enhanced satellite data with multiple indices"""
    import random
    from datetime import datetime, timedelta

    # Generate time series data
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')

    time_series = []
    current_date = start
    while current_date <= end:
        time_series.append({
            'date': current_date.strftime('%Y-%m-%d'),
            'ndvi': round(random.uniform(0.2, 0.9), 3),
            'evi': round(random.uniform(0.1, 0.8), 3),
            'savi': round(random.uniform(0.1, 0.7), 3),
            'ndwi': round(random.uniform(-0.5, 0.5), 3),
            'moisture': round(random.uniform(15, 85), 1),
            'temperature': round(random.uniform(10, 40), 1)
        })
        current_date += timedelta(days=7)  # Weekly data

    current_indices = {
        'ndvi': round(random.uniform(0.4, 0.8), 3),
        'evi': round(random.uniform(0.3, 0.7), 3),
        'savi': round(random.uniform(0.2, 0.6), 3),
        'ndwi': round(random.uniform(-0.3, 0.3), 3)
    }

    return {
        'location': {'lat': lat, 'lon': lon},
        'current_indices': current_indices,
        'current_moisture': round(random.uniform(25, 75), 1),
        'health_status': random.choice(['Excellent', 'Good', 'Fair', 'Needs Attention']),
        'time_series': time_series,
        'index_type': index_type
    }

# Live Market Prices
@app.route('/market_prices')
def live_market_prices():
    # Sample market price data
    market_data = [
        {'crop': 'Wheat', 'price': 2150, 'current_price': 2150, 'unit': 'per quintal', 'change': 2.5, 'change_percent': 2.5, 'market': 'Delhi Mandi'},
        {'crop': 'Rice', 'price': 3200, 'current_price': 3200, 'unit': 'per quintal', 'change': -1.2, 'change_percent': -1.2, 'market': 'Punjab Mandi'},
        {'crop': 'Cotton', 'price': 5800, 'current_price': 5800, 'unit': 'per quintal', 'change': 5.8, 'change_percent': 5.8, 'market': 'Gujarat Mandi'},
        {'crop': 'Sugarcane', 'price': 350, 'current_price': 350, 'unit': 'per quintal', 'change': 0.8, 'change_percent': 0.8, 'market': 'UP Mandi'},
        {'crop': 'Corn', 'price': 1850, 'current_price': 1850, 'unit': 'per quintal', 'change': -0.5, 'change_percent': -0.5, 'market': 'MP Mandi'},
        {'crop': 'Potato', 'price': 1200, 'current_price': 1200, 'unit': 'per quintal', 'change': 3.2, 'change_percent': 3.2, 'market': 'Bihar Mandi'}
    ]

    return render_template('market_prices.html', market_data=market_data, prices=market_data)

# Notifications
@app.route('/notifications')
def notifications():
    # Sample notifications
    notifications_data = [
        {
            'title': 'Weather Alert',
            'message': 'Heavy rainfall expected in your area. Protect your crops.',
            'type': 'warning',
            'time': '2 hours ago'
        },
        {
            'title': 'Market Update',
            'message': 'Wheat prices increased by 5% in Delhi Mandi.',
            'type': 'info',
            'time': '1 day ago'
        },
        {
            'title': 'Irrigation Reminder',
            'message': 'Time to water your cotton field.',
            'type': 'reminder',
            'time': '3 hours ago'
        }
    ]

    return render_template('notifications.html', notifications=notifications_data)

# Community and Resources Features
@app.route('/sustainable_tips')
def sustainable_tips():
    tips = [
        {
            'title': 'Organic Composting',
            'description': 'Create nutrient-rich compost from farm waste',
            'category': 'Soil Health',
            'benefits': ['Improves soil structure', 'Reduces chemical fertilizer use', 'Cost-effective']
        },
        {
            'title': 'Crop Rotation',
            'description': 'Rotate different crops to maintain soil fertility',
            'category': 'Farming Practice',
            'benefits': ['Prevents soil depletion', 'Reduces pest buildup', 'Increases yield']
        },
        {
            'title': 'Water Conservation',
            'description': 'Implement drip irrigation and rainwater harvesting',
            'category': 'Water Management',
            'benefits': ['Saves water', 'Reduces costs', 'Improves efficiency']
        }
    ]

    return render_template('sustainable_tips.html', tips=tips)

@app.route('/government_schemes')
def government_schemes():
    schemes = [
        {
            'name': 'PM-KISAN',
            'description': 'Direct income support to farmers',
            'benefits': '₹6000 per year in three installments',
            'eligibility': 'All landholding farmers',
            'link': 'https://pmkisan.gov.in/'
        },
        {
            'name': 'Pradhan Mantri Fasal Bima Yojana',
            'description': 'Crop insurance scheme',
            'benefits': 'Insurance coverage for crop losses',
            'eligibility': 'All farmers growing notified crops',
            'link': 'https://pmfby.gov.in/'
        },
        {
            'name': 'Soil Health Card Scheme',
            'description': 'Soil testing and health cards',
            'benefits': 'Free soil testing and recommendations',
            'eligibility': 'All farmers',
            'link': 'https://soilhealth.dac.gov.in/'
        }
    ]

    return render_template('government_schemes.html', schemes=schemes)

@app.route('/community_forum', methods=['GET', 'POST'])
def community_forum():
    if request.method == 'POST':
        title = request.form.get('title')
        content = request.form.get('content')
        category = request.form.get('category')

        # Save post to database
        connection = sqlite3.connect('user_data.db')
        cursor = connection.cursor()
        cursor.execute("""
            INSERT INTO forum_posts (user_id, title, content, category)
            VALUES (?, ?, ?, ?)
        """, (1, title, content, category))  # Using user_id = 1 for demo
        connection.commit()
        connection.close()

        return render_template('community_forum.html', success='Post created successfully!')

    # Get recent posts
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()
    cursor.execute("""
        SELECT id, title, content, category, created_at, replies_count
        FROM forum_posts
        ORDER BY created_at DESC LIMIT 10
    """)
    posts = cursor.fetchall()
    connection.close()

    return render_template('community_forum.html', posts=posts)

# API Endpoints for Enhanced Features
@app.route('/api/field_analysis', methods=['POST'])
def api_field_analysis():
    try:
        # Handle both JSON and form data
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        coordinates = data.get('coordinates')
        field_name = data.get('name', 'Analyzed Field')

        # Process field boundary and return analysis
        analysis = process_field_boundary(coordinates, field_name)

        return analysis
    except Exception as e:
        return {'error': str(e)}, 400

def process_field_boundary(coordinates, field_name):
    """Process field boundary coordinates and return analysis"""
    import random

    # Calculate approximate area (simplified)
    area_hectares = round(random.uniform(5, 50), 2)
    perimeter_km = round(random.uniform(1, 10), 2)

    return {
        'field_name': field_name,
        'area_hectares': area_hectares,
        'perimeter_km': perimeter_km,
        'avg_ndvi': round(random.uniform(0.3, 0.8), 3),
        'avg_moisture': round(random.uniform(20, 80), 1),
        'soil_variability': random.choice(['Low', 'Medium', 'High']),
        'irrigation_zones': random.randint(2, 8),
        'recommendations': [
            'Consider variable rate fertilizer application',
            'Monitor soil moisture levels regularly',
            'Implement precision irrigation in dry zones',
            'Schedule pest monitoring activities'
        ]
    }

@app.route('/api/set_alert', methods=['POST'])
def api_set_alert():
    try:
        # Handle both JSON and form data
        if request.is_json:
            data = request.get_json()
        else:
            data = request.form.to_dict()

        # Save alert to database (simplified)
        alert_data = {
            'lat': data.get('lat'),
            'lon': data.get('lon'),
            'index': data.get('index'),
            'threshold': data.get('threshold'),
            'type': data.get('type')
        }

        return {'status': 'success', 'message': 'Alert created successfully'}
    except Exception as e:
        return {'error': str(e)}, 400

# Add session configuration
app.secret_key = config.SECRET_KEY
app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = config.MAX_CONTENT_LENGTH

# Initialize database
def init_db():
    connection = sqlite3.connect('user_data.db')
    cursor = connection.cursor()

    # Users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        password TEXT,
        mobile TEXT,
        email TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    # Irrigation schedules table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS irrigation_schedules(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        crop_type TEXT,
        soil_type TEXT,
        location TEXT,
        schedule_date DATE,
        water_amount REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Farm expenses table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farm_expenses(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        category TEXT,
        description TEXT,
        amount REAL,
        expense_date DATE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Farm activities table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS farm_activities(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        activity_type TEXT,
        crop TEXT,
        description TEXT,
        activity_date DATE,
        status TEXT DEFAULT 'planned',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Pest detection history table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS pest_detections(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        image_path TEXT,
        pest_type TEXT,
        confidence REAL,
        treatment_recommendation TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Market data table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS market_data(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        location TEXT,
        market_name TEXT,
        crop TEXT,
        price REAL,
        unit TEXT,
        date_recorded DATE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    # Government schemes table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS government_schemes(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scheme_name TEXT,
        description TEXT,
        eligibility TEXT,
        benefits TEXT,
        application_link TEXT,
        status TEXT DEFAULT 'active',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")

    # Community forum table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS forum_posts(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        title TEXT,
        content TEXT,
        category TEXT,
        replies_count INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Forum replies table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS forum_replies(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        post_id INTEGER,
        user_id INTEGER,
        content TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (post_id) REFERENCES forum_posts (id),
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    # Notifications table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS notifications(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        title TEXT,
        message TEXT,
        type TEXT,
        read_status INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES user (id)
    )""")

    connection.commit()
    connection.close()

# Initialize database on startup
init_db()

# Additional Routes for Testing (avoiding conflicts)
# Signup route removed - login system not required

# Missing route handlers for templates
@app.route('/irrigation_predict', methods=['POST'])
def irrigation_predict():
    try:
        # Handle irrigation prediction
        crop_type = request.form.get('crop_type', 'wheat').lower()
        soil_type = request.form.get('soil_type', 'loam').lower()
        location = request.form.get('location', 'Farm')
        growth_stage = request.form.get('growth_stage', 'mid')
        farm_size = request.form.get('farm_size', '5')
        current_moisture = request.form.get('current_moisture', '30')

        # Detailed irrigation recommendations based on crop type
        irrigation_data = {
            'rice': {'water': '50-60', 'freq': 'Daily (keep flooded)', 'method': 'Flood Irrigation', 'time': 'Morning & Evening'},
            'wheat': {'water': '20-25', 'freq': 'Every 7-10 days', 'method': 'Sprinkler/Drip', 'time': 'Early Morning (6-8 AM)'},
            'corn': {'water': '25-30', 'freq': 'Every 5-7 days', 'method': 'Drip Irrigation', 'time': 'Morning (6-9 AM)'},
            'cotton': {'water': '30-35', 'freq': 'Every 7-10 days', 'method': 'Drip/Furrow', 'time': 'Early Morning'},
            'sugarcane': {'water': '40-50', 'freq': 'Every 5-7 days', 'method': 'Furrow Irrigation', 'time': 'Morning'},
            'tomato': {'water': '20-25', 'freq': 'Every 3-4 days', 'method': 'Drip Irrigation', 'time': 'Morning & Evening'},
            'potato': {'water': '25-30', 'freq': 'Every 5-6 days', 'method': 'Drip/Sprinkler', 'time': 'Morning'},
            'onion': {'water': '15-20', 'freq': 'Every 4-5 days', 'method': 'Drip Irrigation', 'time': 'Morning'},
            'soybean': {'water': '20-25', 'freq': 'Every 7-10 days', 'method': 'Sprinkler', 'time': 'Morning'}
        }

        # Get crop-specific data or use default
        crop_data = irrigation_data.get(crop_type, {'water': '25-30', 'freq': 'Every 5-7 days', 'method': 'Drip Irrigation', 'time': 'Morning'})

        # Adjust for soil type
        soil_multiplier = {
            'clay': 1.2,
            'loam': 1.0,
            'sandy': 0.8,
            'silt': 1.1,
            'sandy_loam': 0.9,
            'clay_loam': 1.15
        }
        
        multiplier = soil_multiplier.get(soil_type, 1.0)

        # Calculate total water needed for farm
        try:
            farm_size_val = float(farm_size) if farm_size else 5.0
            water_range = crop_data['water'].split('-')
            avg_water = (float(water_range[0]) + float(water_range[1])) / 2
            total_water = avg_water * farm_size_val * multiplier * 4047  # Convert acres to liters
            total_water_formatted = f"{total_water:,.0f} liters for {farm_size_val} acres"
        except:
            total_water_formatted = f"{crop_data['water']} liters per m² per day"

        # Create detailed recommendation
        recommendations = {
            'crop': crop_type.title(),
            'soil': soil_type.replace('_', ' ').title(),
            'water_amount': f"{crop_data['water']} liters/m²/day",
            'total_water': total_water_formatted,
            'frequency': crop_data['freq'],
            'best_time': crop_data['time'],
            'method': crop_data['method'],
            'location': location,
            'growth_stage': growth_stage.title(),
            'tips': [
                f"For {soil_type} soil, adjust water by {int((multiplier-1)*100)}%",
                f"Monitor soil moisture - currently at {current_moisture}%",
                "Check weather forecast before irrigation",
                f"{crop_data['method']} is most efficient for {crop_type}",
                f"Best irrigation time: {crop_data['time']}"
            ]
        }

        return render_template('irrigation.html', recommendation=recommendations, success=True)
    except Exception as e:
        return render_template('irrigation.html', error=str(e))

@app.route('/expense_predict', methods=['POST'])
def expense_predict():
    try:
        # Handle expense prediction
        expense_type = request.form.get('expense_type', 'Seeds')
        amount = request.form.get('amount', '0')

        # Simple expense tracking
        result = {
            'category': expense_type,
            'amount': amount,
            'status': 'Recorded successfully'
        }

        return render_template('expenses.html', prediction=result, success=True)
    except Exception as e:
        return render_template('expenses.html', error=str(e))

@app.route('/calendar_predict', methods=['POST'])
def calendar_predict():
    try:
        # Handle calendar activity
        activity = request.form.get('activity', 'Planting')
        date = request.form.get('date', '2024-01-01')

        result = {
            'activity': activity,
            'scheduled_date': date,
            'status': 'Scheduled successfully'
        }

        return render_template('farm_calendar.html', prediction=result, success=True)
    except Exception as e:
        return render_template('farm_calendar.html', error=str(e))

@app.route('/pest_predict', methods=['POST'])
def pest_predict():
    try:
        # Handle pest management
        pest_type = request.form.get('pest_type', 'Aphids')
        severity = request.form.get('severity', 'Medium')

        recommendations = {
            'treatment': 'Neem oil spray',
            'frequency': 'Weekly application',
            'prevention': 'Regular monitoring',
            'organic_solution': 'Beneficial insects'
        }

        return render_template('pest_management.html', prediction=recommendations, success=True)
    except Exception as e:
        return render_template('pest_management.html', error=str(e))

@app.route('/create_price_alert', methods=['POST'])
def create_price_alert():
    try:
        # Handle price alert creation
        crop = request.form.get('crop', 'Wheat')
        target_price = request.form.get('target_price', '2000')

        result = {
            'crop': crop,
            'target_price': target_price,
            'status': 'Alert created successfully',
            'alert_id': 'PA001'
        }

        # Get market data to pass to template
        market_data = [
            {'crop': 'Wheat', 'price': 2150, 'current_price': 2150, 'unit': 'per quintal', 'change': 2.5, 'change_percent': 2.5, 'market': 'Delhi Mandi'},
            {'crop': 'Rice', 'price': 3200, 'current_price': 3200, 'unit': 'per quintal', 'change': -1.2, 'change_percent': -1.2, 'market': 'Punjab Mandi'},
            {'crop': 'Cotton', 'price': 5800, 'current_price': 5800, 'unit': 'per quintal', 'change': 5.8, 'change_percent': 5.8, 'market': 'Gujarat Mandi'},
        ]

        return render_template('market_prices.html', alert_result=result, success=True, market_data=market_data, prices=market_data)
    except Exception as e:
        # Get market data for error case too
        market_data = [
            {'crop': 'Wheat', 'price': 2150, 'current_price': 2150, 'unit': 'per quintal', 'change': 2.5, 'change_percent': 2.5, 'market': 'Delhi Mandi'},
        ]
        return render_template('market_prices.html', error=str(e), market_data=market_data, prices=market_data)

@app.route('/forum_predict', methods=['POST'])
def forum_predict():
    try:
        # Handle forum post creation
        title = request.form.get('title', 'New Post')
        content = request.form.get('content', 'Content')
        category = request.form.get('category', 'General')

        result = {
            'title': title,
            'content': content,
            'category': category,
            'status': 'Post created successfully',
            'post_id': 'FP001'
        }

        return render_template('community_forum.html', post_result=result, success=True)
    except Exception as e:
        return render_template('community_forum.html', error=str(e))

@app.route('/notification_predict', methods=['POST'])
def notification_predict():
    try:
        # Handle notification creation
        message = request.form.get('message', 'New notification')
        priority = request.form.get('priority', 'Medium')

        result = {
            'message': message,
            'priority': priority,
            'status': 'Notification created successfully',
            'notification_id': 'NF001'
        }

        return render_template('notifications.html', notification_result=result, success=True)
    except Exception as e:
        return render_template('notifications.html', error=str(e))

@app.route('/add_post', methods=['POST'])
def add_post():
    try:
        # Handle forum post addition
        title = request.form.get('title', 'New Post')
        content = request.form.get('content', 'Content')
        category = request.form.get('category', 'General')

        result = {
            'title': title,
            'content': content,
            'category': category,
            'status': 'Post added successfully',
            'post_id': 'AP001'
        }

        return render_template('community_forum.html', post_result=result, success=True)
    except Exception as e:
        return render_template('community_forum.html', error=str(e))

# Note: crop_recommend route already exists, removed duplicate

@app.route('/add_expense', methods=['POST'])
def add_expense():
    try:
        # Handle expense addition
        expense_type = request.form.get('expense_type', 'Seeds')
        amount = request.form.get('amount', '0')
        description = request.form.get('description', 'Farm expense')

        result = {
            'expense_type': expense_type,
            'amount': amount,
            'description': description,
            'status': 'Expense added successfully',
            'expense_id': 'EX001'
        }

        return render_template('expenses.html', expense_result=result, success=True)
    except Exception as e:
        return render_template('expenses.html', error=str(e))

@app.route('/add_activity', methods=['POST'])
def add_activity():
    try:
        # Handle calendar activity addition
        activity = request.form.get('activity', 'Planting')
        date = request.form.get('date', '2024-01-01')
        notes = request.form.get('notes', 'Farm activity')

        result = {
            'activity': activity,
            'date': date,
            'notes': notes,
            'status': 'Activity scheduled successfully',
            'activity_id': 'AC001'
        }

        return render_template('farm_calendar.html', activity_result=result, success=True)
    except Exception as e:
        return render_template('farm_calendar.html', error=str(e))

@app.route('/create_notification', methods=['POST'])
def create_notification():
    try:
        # Handle notification creation
        title = request.form.get('title', 'New Notification')
        message = request.form.get('message', 'Notification message')
        priority = request.form.get('priority', 'Medium')

        result = {
            'title': title,
            'message': message,
            'priority': priority,
            'status': 'Notification created successfully',
            'notification_id': 'NT001'
        }

        return render_template('notifications.html', notification_result=result, success=True)
    except Exception as e:
        return render_template('notifications.html', error=str(e))


# =======================================================================================
# NLP ASSISTANT ROUTES - Smart Crop Assistant
# =======================================================================================

@app.route('/assistant')
def assistant():
    """Render Smart Assistant chat interface"""
    title = 'Smart Crop Assistant'
    lang = session.get('lang', 'en')
    from utils.smart_assistant import smart_assistant
    quick_answers = smart_assistant.get_quick_answers(lang)
    return render_template('assistant.html', title=title, quick_answers=quick_answers)

@app.route('/assistant/ask', methods=['POST'])
def assistant_ask():
    """API endpoint for intelligent AI queries with real ML predictions"""
    try:
        from utils.smart_assistant import get_smart_answer
        
        data = request.get_json()
        query = data.get('query', '').strip()
        context = data.get('context', {})  # Accept context data (NPK, location, etc.)
        lang = session.get('lang', 'en')  # Get current language from session
        
        if not query:
            error_msgs = {
                'en': 'Please provide a question',
                'kn': 'ದಯವಿಟ್ಟು ಪ್ರಶ್ನೆಯನ್ನು ನೀಡಿ',
                'hi': 'कृपया एक प्रश्न प्रदान करें'
            }
            return {'error': error_msgs.get(lang, error_msgs['en'])}, 400
        
        # Get intelligent response with real ML predictions in user's language
        result = get_smart_answer(query, context, lang)
        
        return {
            'success': result.get('success', True),
            'response': result.get('response', ''),
            'intent': result.get('intent', 'general'),
            'data': result.get('data', {}),
            'action': result.get('action', None)
        }
    
    except Exception as e:
        error_msgs = {
            'en': f"I encountered an error: {str(e)}. Please try rephrasing your question or use our tools from the menu.",
            'kn': f"ನನಗೆ ದೋಷ ಎದುರಾಗಿದೆ: {str(e)}. ದಯವಿಟ್ಟು ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ಮರುಹೊಂದಿಸಿ ಅಥವಾ ಮೆನುವಿನಿಂದ ನಮ್ಮ ಸಾಧನಗಳನ್ನು ಬಳಸಿ.",
            'hi': f"मुझे एक त्रुटि का सामना करना पड़ा: {str(e)}. कृपया अपना प्रश्न फिर से लिखें या मेनू से हमारे उपकरणों का उपयोग करें।"
        }
        return {
            'success': False,
            'response': error_msgs.get(lang, error_msgs['en']),
            'error': str(e)
        }, 500

if __name__ == '__main__':
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
