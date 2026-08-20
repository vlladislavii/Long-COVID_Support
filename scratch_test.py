import asyncio
import torch
import sys
sys.path.insert(0, '.')
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.services.inference import InferenceService
from app.config import settings
import uuid
import warnings
warnings.filterwarnings('ignore')

async def run():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as db:
        service = InferenceService(db)
        model = service._load_model()
        model.eval()
        pid = uuid.UUID("50c9fd52-92ce-4f9e-a38a-03e1189be74e")
        meas = await service._fetch_window(pid)
        print(f"Loaded {len(meas)} measurements")
        arr = service._preprocess(meas)
        xb = torch.from_numpy(arr).unsqueeze(0)
        print("X shape:", xb.shape)
        
        base = model(xb)[0, 1].item()
        print("Base logit:", base)
        
        for c in range(8):
            xm = xb.clone()
            xm[:, :, c] = 0.0
            diff = abs(base - model(xm)[0, 1].item())
            print(f"Chan {c} Diff: {diff} (Scaled: {diff * 2.5})")
            
        print("\nLast 3 rows of Data:")
        print(xb[0, -3:, :])

if __name__ == "__main__":
    asyncio.run(run())
