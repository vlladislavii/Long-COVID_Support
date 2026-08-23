from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import hashlib

from app.db import get_db
from app.models.orm import User, Patient
from app.schemas.schemas import UserRegister, UserLogin, UserRead

router = APIRouter(prefix="/auth", tags=["auth"])

def verify_password(plain_password, hashed_password):
    return get_password_hash(plain_password) == hashed_password

def get_password_hash(password):
    return hashlib.sha256(password.encode()).hexdigest()

@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(payload: UserRegister, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.username == payload.username))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Username already registered")
        
    hashed_pwd = get_password_hash(payload.password)
    user = User(username=payload.username, password_hash=hashed_pwd)
    db.add(user)
    await db.flush()
    
    patient = Patient(user_id=user.id, age=payload.age, sex=payload.sex)
    db.add(patient)
    await db.commit()
    await db.refresh(user)
    await db.refresh(patient)
    
    return {"id": user.id, "username": user.username, "patient_id": patient.id}

@router.post("/login")
async def login(payload: UserLogin, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.username == payload.username))
    user = result.scalar_one_or_none()
    
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
        
    p_result = await db.execute(select(Patient).where(Patient.user_id == user.id))
    patient = p_result.scalar_one_or_none()
    patient_id = patient.id if patient else None
        
    return {"id": user.id, "username": user.username, "patient_id": patient_id}
