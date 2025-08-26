from pydantic_settings import BaseSettings


class TrainSettings(BaseSettings):
    test_size: float = 0.2
    random_state: int = 42


class Settings(BaseSettings):
    train: TrainSettings = TrainSettings()


settings = Settings()
