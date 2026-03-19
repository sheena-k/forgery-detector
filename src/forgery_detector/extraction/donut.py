from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import torch

class IDParser:
    def __init__(self):
        self.processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")
        self.model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def extract(self, image_path):
        image = Image.open(image_path).convert("RGB")
    
        # 1. Prepare Inputs
        # We use a 'task' prompt
        task_prompt = "<s_id_card>" 
        decoder_input_ids = self.processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids

        pixel_values = self.processor(image, return_tensors="pt").pixel_values

        # 2. Generate with constrained parameters
        outputs = self.model.generate(
            pixel_values.to(self.device),
            decoder_input_ids=decoder_input_ids.to(self.device),
            max_length=512,
            early_stopping=True,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            use_cache=True,
            num_beams=1, # Fast inference for POC
            bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
            return_dict_in_generate=True,
        )

        # Use the processor's built-in JSON converter
        prediction = self.processor.batch_decode(outputs.sequences)[0]
        prediction = self.processor.token2json(prediction)
    
        return prediction