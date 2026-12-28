"""Project settings that are shared by all notebooks."""

PERSON = "Person"
MOTOR_VEHICLE = "Motor vehicle"
BICYCLE = "Bicycle"

# The order defines the class number: Person = 0, Motor vehicle = 1, Bicycle = 2
CLASSES = [PERSON, MOTOR_VEHICLE, BICYCLE]

# Words that identify each class in the captions written by people
CLASS_WORDS = {
    PERSON: {
        "person", "people", "man", "men", "woman", "women", "boy", "boys",
        "girl", "girls", "child", "children", "kid", "kids", "lady", "ladies",
        "guy", "guys", "baby", "worker", "workers", "crowd",
    },
    MOTOR_VEHICLE: {
        "car", "cars", "truck", "trucks", "bus", "buses", "van", "vans",
        "taxi", "taxis", "cab", "cabs", "suv", "suvs", "jeep", "jeeps",
        "ambulance", "motorcycle", "motorcycles", "motorbike", "motorbikes",
    },
    BICYCLE: {"bicycle", "bicycles", "bike", "bikes"},
}

# Words that we ask SAM3 to find, and the class that each word belongs to.
# SAM3 understands meaning, so plural forms ("cars") are not needed.
# Group words ("people", "crowd") are left out: we want one box per person.
SAM3_PROMPTS = {
    "person": PERSON,
    "man": PERSON,
    "woman": PERSON,
    "child": PERSON,
    "baby": PERSON,
    "car": MOTOR_VEHICLE,
    "truck": MOTOR_VEHICLE,
    "bus": MOTOR_VEHICLE,
    "van": MOTOR_VEHICLE,
    "taxi": MOTOR_VEHICLE,
    "jeep": MOTOR_VEHICLE,
    "suv": MOTOR_VEHICLE,
    "ambulance": MOTOR_VEHICLE,
    "motorcycle": MOTOR_VEHICLE,
    "motorbike": MOTOR_VEHICLE,
    "bicycle": BICYCLE,
    "bike": BICYCLE,
}
