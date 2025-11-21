"""
Configuration file for AgroPro application
Handles environment variables and application settings
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Flask Configuration
SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key-change-in-production')
FLASK_ENV = os.getenv('FLASK_ENV', 'development')
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'

# API Keys
weather_api_key = os.getenv('WEATHER_API_KEY', '')

# Database Configuration
DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///user_data.db')

# Upload Configuration
UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'static/uploads')
MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))  # 16MB default

# Application Settings
HOST = os.getenv('HOST', '127.0.0.1')
PORT = int(os.getenv('PORT', 5000))

# Validate critical configurations
if not weather_api_key:
    print("⚠️  WARNING: WEATHER_API_KEY not set. Weather feature will not work.")
    print("   Get a free API key from: https://openweathermap.org/api")

if SECRET_KEY == 'dev-secret-key-change-in-production' and FLASK_ENV == 'production':
    print("⚠️  WARNING: Using default SECRET_KEY in production! Please set a secure key.")
