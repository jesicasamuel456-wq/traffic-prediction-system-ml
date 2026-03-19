from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import networkx as nx
import os

app = FastAPI(title="Emergency Vehicle Route Priority System")

# Better CORS config for local frontend server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model_path = "models/ambulance_model.pkl"
model = None

if os.path.exists(model_path):
    model = joblib.load(model_path)

# Create sample road network graph
G = nx.Graph()

roads = [
    ("Hospital", "A", 2),
    ("A", "B", 3),
    ("B", "C", 4),
    ("C", "Accident Spot", 2),
    ("Hospital", "D", 5),
    ("D", "E", 2),
    ("E", "Accident Spot", 3),
    ("A", "E", 4),
]

for u, v, w in roads:
    G.add_edge(u, v, weight=w)

class TrafficInput(BaseModel):
    distance_km: float
    traffic_level: int
    signal_count: int
    road_condition: int
    weather_score: int

@app.get("/")
def home():
    return {
        "message": "Emergency Vehicle Route Priority System API is running!"
    }

@app.post("/predict")
def predict_priority(data: TrafficInput):
    global model

    if model is None:
        return {"error": "Model not found. Run train_model.py first."}

    features = [[
        data.distance_km,
        data.traffic_level,
        data.signal_count,
        data.road_condition,
        data.weather_score
    ]]

    prediction = model.predict(features)[0]

    shortest_path = nx.shortest_path(
        G,
        source="Hospital",
        target="Accident Spot",
        weight="weight"
    )

    shortest_distance = nx.shortest_path_length(
        G,
        source="Hospital",
        target="Accident Spot",
        weight="weight"
    )

    return {
        "ambulance_priority": int(prediction),
        "recommended_route": shortest_path,
        "route_distance_km": shortest_distance
    }