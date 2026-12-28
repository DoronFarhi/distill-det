import torch
from transformers import Sam3Model, Sam3Processor

from src.config import SAM3_PROMPTS


class Sam3Teacher:
    """SAM3: finds every object that matches a short text prompt."""

    def __init__(self, name="facebook/sam3"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = Sam3Processor.from_pretrained(name)
        self.model = Sam3Model.from_pretrained(name).to(self.device).eval()

    @torch.inference_mode()  # No training here, so gradients are not stored
    def detect(self, image, threshold=0.5):
        """Return boxes, classes, prompt words and confidence scores."""
        result = {"bboxes": [], "labels": [], "words": [], "scores": []}

        # Analyzing the image is the slow part, so we do it once for all the words
        pixels = self.processor(images=image, return_tensors="pt").to(self.device)
        features = self.model.get_vision_features(pixel_values=pixels["pixel_values"])

        # SAM3 searches for one concept at a time, so we ask once per word
        for word, label in SAM3_PROMPTS.items():
            text = self.processor(text=word, return_tensors="pt").to(self.device)
            outputs = self.model(vision_embeds=features, **text)

            # Keep confident boxes, in pixel coordinates of the original image
            found = self.processor.post_process_object_detection(
                outputs,
                threshold=threshold,
                target_sizes=[(image.height, image.width)],
            )[0]
            for box, score in zip(found["boxes"].tolist(), found["scores"].tolist()):
                result["bboxes"].append(box)
                result["labels"].append(label)
                result["words"].append(word)
                result["scores"].append(score)
        return result
