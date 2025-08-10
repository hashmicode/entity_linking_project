import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://entity_user:yourpassword@localhost/entity_linking_db")
