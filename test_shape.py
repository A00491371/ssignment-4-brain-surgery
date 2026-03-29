import torch
from model_wrapper import LLMWrapper

wrapper = LLMWrapper(device='cpu')
tokens, acts = wrapper.get_activations("Hello world, this is a test.")
print("tokens shape:", tokens.shape)
print("acts shape:", acts.shape)
print("acts:", acts)
