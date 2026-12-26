import torch
from transformers import AutoProcessor, Florence2ForConditionalGeneration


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