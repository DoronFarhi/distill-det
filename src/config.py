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
# We chose them in Notebook 2, by testing the words in TEST_PROMPTS.
SAM3_PROMPTS = {
    "person": PERSON,
    "car": MOTOR_VEHICLE,
    "truck": MOTOR_VEHICLE,
    "bus": MOTOR_VEHICLE,
    "van": MOTOR_VEHICLE,
    "motorcycle": MOTOR_VEHICLE,
    "bicycle": BICYCLE,
}

# All the words that we tested on the sample of 100 images
TEST_PROMPTS = {
    **SAM3_PROMPTS,
    "man": PERSON,
    "woman": PERSON,
    "child": PERSON,
    "baby": PERSON,
    "taxi": MOTOR_VEHICLE,
    "jeep": MOTOR_VEHICLE,
    "suv": MOTOR_VEHICLE,
    "ambulance": MOTOR_VEHICLE,
    "motorbike": MOTOR_VEHICLE,
    "bike": BICYCLE,
}

# We save every box above this score, so we can test higher limits later
SAVED_SCORE = 0.3

# Hyperparameters, chosen by eye in Notebook 2
SCORE_LIMIT = 0.5  # Keep a box if its score is at least this value
IOU_LIMIT = 0.9    # Two boxes above this overlap are the same object
