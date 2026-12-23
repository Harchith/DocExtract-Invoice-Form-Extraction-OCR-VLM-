"""Qwen2-VL extraction straight from the image (no OCR). Same prompt, validation and repair loop as the text path.
NOT exercised in the offline build environment (model weights could not be downloaded there): run it on a GPU and read the outputs."""
from .llm_extract import PROMPT, extract_with_repair


class VLMExtractor:
    name = "vlm"

    def __init__(self, model_id="Qwen/Qwen2-VL-2B-Instruct", retries=2, max_new_tokens=300):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        dt = torch.float16 if torch.cuda.is_available() else torch.float32
        try: self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, dtype=dt, device_map="auto")
        except TypeError: self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=dt, device_map="auto")
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
        self.retries, self.max_new = retries, max_new_tokens

    def _ask(self, image, extra):
        import torch
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(body="The invoice is the image above.") + extra}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    def extract(self, boxes, image_path=None):
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        return extract_with_repair(lambda extra: self._ask(img, extra), self.retries)
