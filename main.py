import os
# Override Apple Silicon's strict memory allocation limits for massive (16GB+) models
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
from model_wrapper import LLMWrapper
from data_generator import DataGenerator
from sae import SparseAutoencoder, SAETrainer
from interpret import FeatureInterpreter

def print_system_stats(device, step_name=""):
    mem = 0
    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1024**2
    elif device == "mps":
        mem = torch.mps.current_allocated_memory() / 1024**2
    if mem > 0:
        print(f"[{step_name}] GPU Memory Allocated: {mem:.2f} MB")

def main():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Task 1: Initialize Wrapper (Qwen2.5-0.5B default)
    wrapper = LLMWrapper(device=device)
    print_system_stats(device, "After Model Load")

    # Task 2: Generate Data
    if not os.path.exists("data/activations.pt") or not os.path.exists("data/tokens.pt"):
        generator = DataGenerator(wrapper, max_samples=2000)
        activations, tokens = generator.generate_data("data")
    else:
        print("Loading cached data...")
        activations = torch.load("data/activations.pt", map_location="cpu")
        tokens = torch.load("data/tokens.pt", map_location="cpu")
        
    print(f"Total tokens used from dataset: {len(tokens)}")
    print(f"Activations tensor shape: {activations.shape}")
    print_system_stats(device, "After Data Load")

    # Task 3: Train SAE
    d_in = activations.shape[-1]
    sae = SparseAutoencoder(d_in, expansion_factor=4).to(device)
    trainer = SAETrainer(sae, l1_penalty=1e-3, learning_rate=1e-3, patience=3)
    
    if not os.path.exists("best_sae_model.pt"):
        print("Training Autoencoder...")
        trainer.train(activations, epochs=20, batch_size=512, device=device)
        trainer.plot_metrics()
    else:
        print("Loading pre-trained Autoencoder...")
        sae.load_state_dict(torch.load("best_sae_model.pt", map_location=device))

    # Task 4 & 5: Interpret Features
    print("Interpreting Features...")
    interpreter = FeatureInterpreter(sae.to("cpu"), activations, tokens, wrapper.tokenizer, k=5)
    
    # Let's pick 3 random/heuristic features to investigate manually
    # We will pick dimensions that have some non-zero activations
    print("Analyzing top activating snippets for a target features...")
    # Finding 3 random non-dead features
    target_features = [10, 42, 100] # just some dummy dimensions
    interpreted_features = []
    for f in target_features:
        snippets = interpreter.find_top_snippets(f)
        if len(snippets) > 0 and snippets[0][1] > 0.1: # non-dead
            print(f"\n--- Feature {f} Top Snippets ---")
            for text, val in snippets:
                print(f"Value: {val:.3f} | Text: '{text}'")
            # Task 5: auto interpret
            label = interpreter.auto_interpret(snippets)
            print(f"-> Auto-Interpreted Label: {label}")
            interpreted_features.append(f)
        else:
            print(f"Feature {f} seems dead or low-activation.")

    # Task 6: Clamping / Counterfactual
    if len(interpreted_features) > 1:
        feature_to_clamp = interpreted_features[1] # We pick feature 42 since it has a high natural activation (~7.6)
        print(f"\nFeature Steering (Clamping Feature {feature_to_clamp})")
        
        test_prompt = "The recent advancements in machine learning have shown that"
        base_text, _ = wrapper.generate_and_collect(test_prompt, max_new_tokens=40)
        print(f"[Baseline] Generative output:\n{base_text}\n")
        
        feature_vector = interpreter.get_feature_vector(feature_to_clamp)
        # We set clamp value to 10.0 (slightly above its natural max) instead of arbitrarily high 25.0. 
        wrapper.set_clamping(feature_vector, value=10.0)
        clamped_text, _ = wrapper.generate_and_collect(test_prompt, max_new_tokens=40)
        print(f"[Clamped Feature {feature_to_clamp}] Generative output:\n{clamped_text}\n")
    else:
        print("Could not find an active feature to clamp.")

    print_system_stats(device, "Pipeline Finished")
    print(f"\nProcess finished successfully. Processed a total of {activations.shape[0]} activations across {wrapper.layer_idx} layers.")
    print("Check 'sae_metrics.png' for training graphs.")

if __name__ == "__main__":
    main()
