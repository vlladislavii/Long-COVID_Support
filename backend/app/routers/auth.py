from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from passlib.context import CryptContext

from app.db import get_db
from app.models.orm import User, Patient
from app.schemas.schemas import UserRegister, UserLogin, UserRead

router = APIRouter(prefix="/auth", tags=["auth"])
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

@router.post("/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def register(payload: UserRegister, db: AsyncSession = Depends(get_db)):
    # Check if username exists
    result = await db.execute(select(User).where(User.username == payload.username))
    if result.scalar_one_or_none():
        raise HTTPException(status_code=400, detail="Username already registered")
        
    # Create patient row
    patient = Patient(age=payload.age, sex=payload.sex, severity_cluster=None)
    db.add(patient)
    await db.flush()  # To get patient.id
    
    # Create user row
    hashed_pwd = get_password_hash(payload.password)
    user = User(username=payload.username, password_hash=hashed_pwd, patient_id=patient.id)
    db.add(user)
    
    await db.commit()
    await db.refresh(user)
    return user

@router.post("/login", response_model=UserRead)
async def login(payload: UserLogin, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.username == payload.username))
    user = result.scalar_one_or_none()
    
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
        
    return user
