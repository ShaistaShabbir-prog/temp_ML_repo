from pydantic import BaseSettings

class Settings(BaseSettings):
    project_name: str = 'Template ML Repo'

settings = Settings()
