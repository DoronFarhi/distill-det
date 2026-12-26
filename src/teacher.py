import torch
from transformers import (
    AutoProcessor,
    Florence2ForConditionalGeneration,
    Sam3Model,
    Sam3Processor,
)

from src.config import SAM3_PROMPTS


class FlorenceTeacher:
    """Large pretrained model that generates bounding boxes for our dataset."""

    def __init__(self, name="florence-community/Florence-2-base"):
        # Use the GPU if available, otherwise fall back to CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Half precision saves GPU memory
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            name, dtype=self.dtype
        ).to(self.device).eval()

    @torch.inference_mode()  # No training here, so gradients are not stored
    def detect(self, image, task="<OD>"):
        """Return {"bboxes": [[x1, y1, x2, y2], ...], "labels": [...]}."""
        # Convert the image and the task prompt to tensors
        inputs = self.processor(text=task, images=image, return_tensors="pt")
        inputs = inputs.to(self.device, self.dtype)

        # The model writes the boxes as text tokens
        ids = self.model.generate(**inputs, max_new_tokens=1024, num_beams=3)
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]

        # Parse the text into boxes in pixel coordinates
        result = self.processor.post_process_generation(
            text, task=task, image_size=image.size
        )
        return result[task]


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

        # SAM3 searches for one concept at a time, so we ask once per word
        for word, label in SAM3_PROMPTS.items():
            inputs = self.processor(images=image, text=word, return_tensors="pt")
            outputs = self.model(**inputs.to(self.device))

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
