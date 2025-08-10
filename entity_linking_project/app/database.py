from databases import Database
from app.config import DATABASE_URL

# Create a database connection
database = Database(DATABASE_URL)

async def connect_db():
    await database.connect()

async def disconnect_db():
    await database.disconnect()
