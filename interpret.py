import torch
import numpy as np
from transformers import pipeline

class FeatureInterpreter:
    def __init__(self, sae, activations, tokens, tokenizer, k=10):
        self.sae = sae
        self.sae.eval()
        self.activations = activations
        self.tokens = tokens
        self.tokenizer = tokenizer
        self.k = k # top k snippets to find

    def get_feature_activations(self, feature_idx):
        """ Returns the activations of a specific feature for all data. """
        # We process in batches to avoid OOM
        batch_size = 2048
        feature_acts = []
        with torch.no_grad():
            for i in range(0, len(self.activations), batch_size):
                batch = self.activations[i:i+batch_size]
                # Shift by b_dec, mul by W_enc, add b_enc, relu
                acts = torch.relu(torch.matmul(batch - self.sae.b_dec, self.sae.W_enc.T) + self.sae.b_enc)
                feature_acts.append(acts[:, feature_idx].cpu())
        return torch.cat(feature_acts, dim=0)

    def find_top_snippets(self, feature_idx):
        acts = self.get_feature_activations(feature_idx)
        # Find top k activations
        top_values, top_indices = torch.topk(acts, self.k)
        
        snippets = []
        for idx in top_indices:
            idx = idx.item()
            # We want a window of text around the specific token
            # Let's say +/- 5 tokens
            start_idx = max(0, idx - 10)
            end_idx = min(len(self.tokens), idx + 2)
            
            snippet_tokens = self.tokens[start_idx:end_idx]
            text = self.tokenizer.decode(snippet_tokens)
            snippets.append((text, acts[idx].item()))
            
        return snippets

    def auto_interpret(self, snippets, model_name="facebook/bart-large-mnli"):
        # Very simple automated interpretability technique using zero-shot classification
        # to try and categorize the feature. For a real assignment, using OpenAI API or 
        # local LLaMA to summarize would be better, but this works as an example.
        print("Running automated interpretation...")
        classifier = pipeline("zero-shot-classification", model=model_name, device="cpu")
        texts = [s[0] for s in snippets]
        candidate_labels = ["sports", "politics", "technology", "business", "science", "world news", "art", "names", "locations"]
        try:
            results = classifier(texts, candidate_labels)
            # Find the most common top label
            top_labels = [r['labels'][0] for r in results]
            from collections import Counter
            most_common = Counter(top_labels).most_common(1)[0][0]
            return most_common
        except Exception as e:
            print("Auto-interpreting failed:", e)
            return "Unknown"

    def get_feature_vector(self, feature_idx):
        # Tied weights -> Decoder weight for the feature is just W_enc[feature_idx]
        return self.sae.W_enc[feature_idx].detach()
