from sqlalchemy import Column, Integer, String, Table, MetaData
from app.database import database

metadata = MetaData()

datasets = Table(
    "datasets",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String, nullable=False),
    Column("description", String),
    Column("file_path", String, nullable=False),
)

async def add_dataset(name: str, description: str, file_path: str):
    query = datasets.insert().values(name=name, description=description, file_path=file_path)
    await database.execute(query)
