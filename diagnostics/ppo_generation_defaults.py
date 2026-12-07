"""Reproduce a generation-default mismatch using a tiny Qwen2 model on CPU."""

import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, eos_token_id=63,
    )).eval()
    model.generation_config.top_p = 0.9
    prompt = torch.tensor([[1, 2, 3, 4]])
    for name, options in (
        ("model defaults", {}),
        ("explicit configuration", {"use_model_defaults": False}),
    ):
        torch.manual_seed(42)
        config = GenerationConfig(
            do_sample=True, max_new_tokens=8, temperature=0.9,
            top_k=0, top_p=1.0, pad_token_id=0, eos_token_id=63,
        )
        with torch.inference_mode():
            generated = model.generate(
                prompt, generation_config=config, return_dict_in_generate=True,
                output_scores=True, **options,
            )
            start = prompt.shape[1]
            tokens = generated.sequences[:, start:]
            scores = torch.stack(generated.scores, dim=1)
            reference = model(generated.sequences).logits[:, start - 1:-1] / config.temperature
            sample_logp = scores.log_softmax(-1).gather(-1, tokens.unsqueeze(-1))
            reference_logp = reference.log_softmax(-1).gather(-1, tokens.unsqueeze(-1))
            difference = (sample_logp - reference_logp).abs().mean().item()
            print(f"{name}: masked logits={torch.isneginf(scores).sum().item()}, "
                  f"mean absolute log probability difference={difference:.6f}")


if __name__ == "__main__":
    main()
