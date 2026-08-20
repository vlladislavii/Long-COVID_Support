import asyncio
import torch
import sys
sys.path.insert(0, '.')
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from app.services.inference import InferenceService
from app.config import settings
import uuid

async def run():
    engine = create_async_engine(settings.DATABASE_URL)
    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with async_session() as db:
        service = InferenceService(db)
        model = service._load_model()
        model.eval()
        pid = uuid.UUID("50c9fd52-92ce-4f9e-a38a-03e1189be74e")
        meas = await service._fetch_window(pid)
        arr = service._preprocess(meas)
        xb = torch.from_numpy(arr).unsqueeze(0)
        
        e_base = model.backbone.encode(xb)
        
        for c in range(8):
            xm = xb.clone()
            xm[:, :, c] = 0.0
            e_mask = model.backbone.encode(xm)
            
            diff = (e_base[:, c] - e_mask[:, c]).abs().max().item()
            print(f"Chan {c} encode diff: {diff}")

if __name__ == "__main__":
    asyncio.run(run())
