import os
import torch
from datasets import load_dataset
from tqdm import tqdm

class DataGenerator:
    def __init__(self, wrapper, dataset_name="ag_news", split="train", max_samples=1000):
        self.wrapper = wrapper
        self.dataset_name = dataset_name
        self.split = split
        self.max_samples = max_samples
        
    def generate_data(self, output_dir="data"):
        print(f"Loading {self.dataset_name} dataset...")
        dataset = load_dataset(self.dataset_name, split=f"{self.split}[:{self.max_samples}]")
        
        all_activations = []
        all_tokens = []
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Determine the text column
        text_col = 'text' if 'text' in dataset.column_names else dataset.column_names[0]
        
        print("Collecting activations...")
        for i, item in enumerate(tqdm(dataset)):
            text = item[text_col]
            # Process in manageable lengths, ignore very short or empty texts
            if len(text.strip()) < 10:
                continue
            
            # Use the wrapper to get activations
            # We just do a forward pass to collect activations for all tokens in the text
            try:
                tokens, acts = self.wrapper.get_activations(text)
                # acts shape: (seq_len, hidden_dim)
                # tokens shape: (seq_len,)
                all_activations.append(acts)
                all_tokens.append(tokens)
            except Exception as e:
                print(f"Error processing item {i}: {e}")
                continue
                
        print("Concatenating tensors...")
        # Concatenate along the sequence dimension
        cat_acts = torch.cat(all_activations, dim=0)
        cat_tokens = torch.cat(all_tokens, dim=0)
        
        act_file = os.path.join(output_dir, "activations.pt")
        tok_file = os.path.join(output_dir, "tokens.pt")
        
        torch.save(cat_acts, act_file)
        torch.save(cat_tokens, tok_file)
        
        print(f"Saved {cat_acts.shape[0]} token activations to {act_file}")
        print(f"Saved {cat_tokens.shape[0]} tokens to {tok_file}")
        
        return cat_acts, cat_tokens
