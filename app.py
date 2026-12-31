from fastapi import FastAPI
from pydantic import BaseModel, Field
import os
import pandas as pd
import pickle
import numpy as np

app = FastAPI()

cities = {
    'SF': (37.7749, -122.4194),
    'LA': (34.0522, -118.2437),
    'SD': (32.7157, -117.1611)
}

def model():
    if os.path.isdir("./models"):
        with open("./models/RandomForestRegression.bin", "rb") as file:
            model = pickle.load(file)
            return model
    else:
        raise FileNotFoundError(f"Model file not found at /models directory")

class HouseFeatures(BaseModel):
    MedInc: float = Field(..., example=8.3252)
    HouseAge: float = Field(..., example=41.0)
    AveRooms: float = Field(..., example=6.9841)
    AveBedrms: float = Field(..., example=1.0238)
    Population: float = Field(..., example=322.0)
    AveOccup: float = Field(..., example=2.5556)
    Latitude: float = Field(..., example=37.88)
    Longitude: float = Field(..., example=-122.23)

@app.get(path="/health", status_code=200)
def get_health():
    return "API is accessible"

@app.post(path="/predict/house-price", status_code=200)
def predict_house_price(features: HouseFeatures):
    regressor = model()
    Bedrms_ratio = features.AveBedrms/features.AveRooms
    persons_per_room = features.AveRooms/features.AveOccup
    data = pd.DataFrame([features.model_dump()])
    for city, (lat, lon) in cities.items():
        data[f'Dist_{city}'] = np.sqrt((data['Latitude'] - lat)**2 + (data['Longitude'] - lon)**2)
    data['Bedrms_ratio'] = pd.DataFrame([Bedrms_ratio])
    data['persons_per_room'] = pd.DataFrame([persons_per_room])
    data['Is_Age_Capped'] = (data['HouseAge'] >= 52.0).astype(int)
    for col in ['MedInc', 'Population', 'AveOccup']:
        data[f'Log_{col}'] = np.log1p(data[col])
    data = data.drop(['MedInc', 'Population', 'AveOccup'], axis=1)
    prediction = regressor.predict(data)[0]
    return f"House price likely to be {prediction*100000:.2f} US dollars"