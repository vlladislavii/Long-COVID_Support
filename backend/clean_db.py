import asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy import text
from app.config import settings

async def clean_db():
    engine = create_async_engine(settings.DATABASE_URL)
    async with engine.begin() as conn:
        print("Dropping anomalies table...")
        await conn.execute(text("DROP TABLE IF EXISTS anomalies CASCADE;"))
        
        print("Dropping unused columns from symptoms table...")
        await conn.execute(text("ALTER TABLE symptoms DROP COLUMN IF EXISTS fatigue;"))
        await conn.execute(text("ALTER TABLE symptoms DROP COLUMN IF EXISTS pain;"))
        await conn.execute(text("ALTER TABLE symptoms DROP COLUMN IF EXISTS brain_fog;"))
        
    await engine.dispose()
    print("Database cleaned successfully!")

if __name__ == "__main__":
    asyncio.run(clean_db())
