"""Frontend configuration"""

import os
from dotenv import load_dotenv

load_dotenv()

# Backend API URL
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

