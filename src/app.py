"""A web page for the phone: take a photo, and get it back with boxes."""

import time
from collections import Counter

import gradio as gr

from src.inference import detect, draw_objects, load_image


def describe(objects, seconds):
    """Write one line: how many objects of every class, and how long it took."""
    counts = Counter(item["class"] for item in objects)
    found = ", ".join(f"{name}: {count}" for name, count in counts.most_common())
    return f"{found or 'No objects found'} ({seconds:.2f} seconds for the model)"


def build_app(model, score_limit=0.5):
    """Build the page around a model that is already loaded. Return the app."""

    def answer(path, limit):
        """Run on the server every time there is a new photo or a new limit."""
        if path is None:   # The photo was removed
            return None, ""
        image = load_image(path)
        start = time.perf_counter()
        objects = detect(model, image, limit)
        seconds = time.perf_counter() - start
        return draw_objects(image, objects), describe(objects, seconds)

    with gr.Blocks(title="distill-det") as app:
        gr.Markdown("# Object detector\nRed: Person. Green: Motor vehicle. Light blue: Bicycle.")
        photo = gr.Image(
            label="Your photo",
            type="filepath",   # Give us the file, so `load_image` can fix its direction
            sources=["upload", "webcam"],
            height=300,        # Small, so the result is close to it on a phone
            webcam_options=gr.WebcamOptions(
                mirror=False, constraints={"video": {"facingMode": "environment"}}  # Back camera
            ),
        )
        limit = gr.Slider(0.3, 0.95, value=score_limit, step=0.05, label="Score limit")
        text = gr.Textbox(label="Found")
        result = gr.Image(
            label="Result", type="pil", format="jpeg", interactive=False,
            buttons=["download", "fullscreen"],   # No button that shares the photo online
        )

        # There is no button: a new photo, or a new limit, runs the model
        photo.change(answer, [photo, limit], [result, text])
        limit.release(answer, [photo, limit], [result, text])
    return app
