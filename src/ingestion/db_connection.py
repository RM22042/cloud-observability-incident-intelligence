from sqlalchemy import create_engine

DATABASE_URL = (
    "postgresql+psycopg://postgres:4336@localhost:5432/cloud_observability_db"
)

engine = create_engine(DATABASE_URL)

print("Database engine created successfully!")

from sqlalchemy import text

with engine.connect() as connection:
    result = connection.execute(
        text("SELECT current_database();")
    )
    print("Connected to database:", result.scalar())