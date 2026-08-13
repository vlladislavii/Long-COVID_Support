from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    DATABASE_URL: str = "postgresql+asyncpg://longcovid_user:longcovid_pass@localhost:5432/longcovid"
    MODEL_CHECKPOINT_DIR: str = "../ml/checkpoints"
    ENV: str = "development"
    MC_DROPOUT_PASSES: int = 50


settings = Settings()
