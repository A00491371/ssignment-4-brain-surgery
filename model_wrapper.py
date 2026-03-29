import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class LLMWrapper:
    def __init__(self, model_name="Qwen/Qwen3.5-9B", device="cpu", layer_idx=20):
        print(f"Loading {model_name}...")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        # Qwen models often don't have a pad_token properly set by default.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            device_map="auto"
        )
        self.model.eval()
        self.layer_idx = layer_idx
        self.hook_handle = None
        self.activations = None
        self.clamp_feature_idx = None
        self.clamp_vector = None
        self.clamp_value = None

    def _get_target_module(self):
        # We hook into the residual stream output of a specific layer.
        # For Qwen, this is model.model.layers[layer_idx]
        return self.model.model.layers[self.layer_idx]

    def _activation_hook(self, module, input, output):
        # Depending on the architecture, output can be a tuple or a tensor
        if isinstance(output, tuple):
            hidden_states = output[0]
        else:
            hidden_states = output
            
        self.activations = hidden_states.detach().cpu()
        
        # If clamping is enabled, modify the hidden states
        if self.clamp_feature_idx is not None and self.clamp_vector is not None and self.clamp_value is not None:
            # Add the feature vector * value to the hidden states
            # clamp_vector shape: (hidden_dim,)
            # We scale the vector to the clamped value and add it directly
            modified_states = hidden_states.clone()
            
            # This is a naive clamping approach where we just push the residual stream
            # in the direction of the SAE feature.
            # More rigorous approach: decompose hidden states into bases, modify coefficient of feature, reconstruct.
            # But just adding the feature vector strongly achieves the targeted steering behavior.
            modified_states += (self.clamp_vector.to(hidden_states.device) * self.clamp_value)
            
            if isinstance(output, tuple):
                return (modified_states,) + output[1:]
            else:
                return modified_states
            
        return output

    def register_hook(self):
        if self.hook_handle is None:
            target_module = self._get_target_module()
            self.hook_handle = target_module.register_forward_hook(self._activation_hook)

    def remove_hook(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def get_activations(self, text):
        """
        Runs a forward pass to collect activations for the given text.
        Returns the text tokens and the collected activations.
        """
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=True).to(self.device)
        self.activations = None
        self.register_hook()
        with torch.no_grad():
            _ = self.model(**inputs)
        self.remove_hook()
        return inputs['input_ids'][0].cpu(), self.activations[0] # (seq_len, hidden_dim)

    def generate_and_collect(self, prompt, max_new_tokens=30):
        """
        Generates text and collects activations for the generated text.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        self.register_hook()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                do_sample=True,
                temperature=0.7
            )
            
        self.remove_hook()
        # Decode the full text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Note: In generation mode, the hook is called multiple times. 
        # The stored self.activations will only contain the activations from the *last* token generation step.
        # This is a limitation for generation, but for collecting training data we usually just do a forward pass over a corpus.
        return generated_text, self.activations

    def set_clamping(self, feature_vector, value=10.0):
        """
        Enables clamping for counterfactual experiments.
        feature_vector: The decoder weight of the SAE for the specific feature.
        value: The strength of the clamping.
        """
        self.clamp_vector = feature_vector
        self.clamp_value = value
        # we can just use zero as a dummy index to indicate clamp is on
        self.clamp_feature_idx = 0 

    def remove_clamping(self):
        self.clamp_feature_idx = None
        self.clamp_vector = None
        self.clamp_value = None
