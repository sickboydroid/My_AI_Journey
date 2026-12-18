from tensorflow.keras.models import load_model
from drawing_ui import create_drawing_app, APP_CSS

num_classes = 5
mapping = [
    "airplane",
    "apple",
    "banana",
    "bicycle",
    "bus",
    "butterfly",
    "car",
    "cat",
    "clock",
    "dog",
    "duck",
    "elephant",
    "fish",
    "flower",
    "frog",
    "guitar",
    "house",
    "ice cream",
    "lion",
    "moon",
    "mushroom",
    "octopus",
    "owl",
    "pizza",
    "rabbit",
    "sailboat",
    "snowman",
    "spider",
    "sun",
    "tree",
]
def_mapping = [
    "sailboat",
    "car",
    "guitar",
    "tree",
    "flower",
    "elephant",
    "apple",
    "octopus",
    "clock",
    "butterfly",
    "snowman",
]
# model = load_model(f"./saved_models/model_{num_classes}.keras")
model = load_model(f"./saved_models/best.keras")
app = create_drawing_app(model, def_mapping)
app.launch(inline=True, height=900, footer_links=[], css=APP_CSS)
