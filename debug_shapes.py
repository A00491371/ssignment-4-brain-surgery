import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys

def main():
    device = "cpu"
    model_name = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, device_map=device)
    
    inputs = tokenizer("Hello world, this is a test.", return_tensors="pt")
    print(f"Inputs length: {inputs['input_ids'].shape}")
    
    def hook(module, inp, out):
        print(f"Layer input[0] shape: {inp[0].shape}")
        if isinstance(out, tuple):
            print(f"Layer out[0] shape: {out[0].shape}")
        else:
            print(f"Layer out shape: {out.shape}")
    
    handle = model.model.layers[12].register_forward_hook(hook)
    with torch.no_grad():
        model(**inputs)
    handle.remove()

if __name__ == "__main__":
    main()
