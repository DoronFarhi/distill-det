"""Project settings that are shared by all stages."""

PERSON = "Person"
VEHICLES = "Vehicles"

# Words that identify each class in the human captions
PERSON_WORDS = {
    "person", "people", "man", "men", "woman", "women", "boy", "boys",
    "girl", "girls", "child", "children", "kid", "kids", "lady", "guy",
    "guys", "baby", "worker", "workers", "crowd",
}

# Road vehicles, including bicycles
VEHICLE_WORDS = {
    "car", "cars", "truck", "trucks", "bus", "buses", "van", "vans",
    "taxi", "taxis", "cab", "cabs", "suv", "suvs", "jeep", "jeeps",
    "motorcycle", "motorcycles", "motorbike", "motorbikes",
    "scooter", "scooters", "ambulance", "vehicle", "vehicles",
    "bicycle", "bicycles", "bike", "bikes",
}
