"""Build P2F on a pretrained VLM and run constrained closed-form answering.

P2F adds to the pretrained model: LoRA on the q/v projections of the LLM, a
second ViT stream for the auxiliary sensor, the interaction modules in the last
two ViT blocks and the pruner after LLM layer 4.
"""

import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoProcessor

from .inputs import LlavaInputs, QwenInputs, answer_constraints
from .metrics import CHOICE_ANSWERS
from .pruning import CrossModalPruner

FAMILIES = ("qwen2_5_vl", "qwen3_vl", "llava_onevision")


def _model_class(family):
    if family == "qwen2_5_vl":
        from .models.qwen2_5_vl import Qwen2_5_VLP2F
        return Qwen2_5_VLP2F
    if family == "qwen3_vl":
        from .models.qwen3_vl import Qwen3VLP2F
        return Qwen3VLP2F
    if family == "llava_onevision":
        from .models.llava_onevision import LlavaOnevisionP2F
        return LlavaOnevisionP2F
    raise ValueError(f"model.family must be one of {FAMILIES}")


class P2FModel(nn.Module):
    """The architecture only; load a P2F weight file with :func:`p2f.weights.load_weights`."""

    def __init__(self, cfg):
        super().__init__()
        model_cfg = cfg["model"]
        family, sensor = model_cfg["family"], cfg["data"]["sensor"]
        loader = {"cache_dir": model_cfg.get("cache_dir"), "revision": model_cfg.get("revision")}
        config = AutoConfig.from_pretrained(model_cfg["name"], **loader)
        model = _model_class(family).from_pretrained(
            model_cfg["name"], config=config, dtype=torch.bfloat16, attn_implementation="sdpa", **loader)
        processor_kwargs = dict(loader)
        if family != "llava_onevision":
            processor_kwargs["max_pixels"] = model_cfg["max_pixels"]
        self.processor = AutoProcessor.from_pretrained(model_cfg["name"], **processor_kwargs)
        tokenizer = self.processor.tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.install_vision(heads=model_cfg["interaction"]["heads"])
        reference = model.get_input_embeddings().weight
        model.pruner = CrossModalPruner(model.config.text_config.hidden_size, **cfg["pruning"]).to(
            device=reference.device, dtype=reference.dtype)
        lora = model_cfg["lora"]
        targets = [name for name, module in model.named_modules()
                   if isinstance(module, nn.Linear) and "language_model" in name.split(".")
                   and any(name.endswith("." + suffix) for suffix in lora["target_modules"])]
        self.model = get_peft_model(model, LoraConfig(
            r=lora["rank"], lora_alpha=lora["alpha"], target_modules=targets, bias="none"))
        build = LlavaInputs if family == "llava_onevision" else QwenInputs
        self.inputs = build(self.processor, self.base.config, sensor, model_cfg["image_size"],
                            cfg["data"].get("roi_markers", False))
        self.requires_grad_(False)
        self.eval()

    @property
    def base(self):
        return self.model.get_base_model()

    def prepare_inputs(self, images, questions, question_types):
        parameter = next(self.model.parameters())
        return self.inputs(images, questions, question_types, device=parameter.device, dtype=parameter.dtype)

    @torch.inference_mode()
    def generate_answers(self, images, questions, question_types, max_new_tokens=8):
        inputs = self.prepare_inputs(images, questions, question_types)
        tokenizer = self.processor.tokenizer
        width = inputs["input_ids"].shape[1]
        constraints = answer_constraints(tokenizer, [CHOICE_ANSWERS[t] for t in question_types], width,
                                         max_new_tokens)
        generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                        use_cache=True, pad_token_id=tokenizer.pad_token_id, **constraints)
        answers = self.processor.batch_decode(generated[:, width:], skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)
        return [answer.strip() for answer in answers]
