"""Schemas Pydantic pour l'API de prediction."""
from pydantic import BaseModel, Field


class SensorInput(BaseModel):
    """
    Schema pour les donnees de capteurs d'un cycle pour une unite.
    Les noms des champs doivent correspondre aux colonnes attendues par le modele.
    """
    unit_id: int = Field(..., gt=0, description="Identifiant de l'unite")
    cycle: int = Field(..., gt=0, description="Cycle de fonctionnement")
    setting_1: float = Field(..., description="Parametre de reglage 1")
    setting_2: float = Field(..., description="Parametre de reglage 2")
    setting_3: float = Field(..., description="Parametre de reglage 3")
    sensor_2: float = Field(..., description="Donnee du capteur 2")
    sensor_3: float = Field(..., description="Donnee du capteur 3")
    sensor_4: float = Field(..., description="Donnee du capteur 4")
    sensor_7: float = Field(..., description="Donnee du capteur 7")
    sensor_8: float = Field(..., description="Donnee du capteur 8")
    sensor_9: float = Field(..., description="Donnee du capteur 9")
    sensor_11: float = Field(..., description="Donnee du capteur 11")
    sensor_12: float = Field(..., description="Donnee du capteur 12")
    sensor_13: float = Field(..., description="Donnee du capteur 13")
    sensor_14: float = Field(..., description="Donnee du capteur 14")
    sensor_15: float = Field(..., description="Donnee du capteur 15")
    sensor_17: float = Field(..., description="Donnee du capteur 17")
    sensor_20: float = Field(..., description="Donnee du capteur 20")
    sensor_21: float = Field(..., description="Donnee du capteur 21")


class PredictionResponse(BaseModel):
    """Schema pour la reponse de prediction de la RUL."""
    unit_id: int = Field(..., description="Identifiant de l'unite")
    predicted_rul: float = Field(..., description="Duree de vie restante predite (RUL)")
    model_version: str = Field(..., description="Version du modele utilise pour la prediction")


class HealthResponse(BaseModel):
    """Schema pour la reponse du endpoint de sante."""
    status: str = Field(..., description="Statut global de l'API ('ok' ou 'error')")
    model_loaded: bool = Field(..., description="Indique si le modele est charge avec succes")
    model_version: str | None = Field(None, description="Version du modele si charge")


class ModelVersionResponse(BaseModel):
    """Schema pour la reponse du endpoint de version du modele."""
    model_name: str = Field(..., description="Nom du modele")
    model_version: str = Field(..., description="Version du modele")
