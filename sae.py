import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os

class SparseAutoencoder(nn.Module):
    def __init__(self, d_in, expansion_factor=4):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_in * expansion_factor
        
        # Tied weights: Encoder weights are just decoder weights transposed.
        # W_enc expects dimensions (d_out, d_in) but Linear in pytorch is (out_features, in_features)
        # We will manually create the parameters.
        self.W_enc = nn.Parameter(torch.nn.init.kaiming_uniform_(torch.empty(self.d_out, self.d_in)))
        self.b_enc = nn.Parameter(torch.zeros(self.d_out))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))

    def encode(self, x):
        # x shape: (batch_size, d_in)
        # Shift with decoder bias, multiply by W_enc, add b_enc, ReLU
        pre_acts = torch.matmul(x - self.b_dec, self.W_enc.T) + self.b_enc
        acts = torch.relu(pre_acts)
        return acts

    def decode(self, acts):
        # acts shape: (batch_size, d_out)
        # Tied weights: W_dec = W_enc.T 
        # So we multiply by W_enc, and add self.b_dec
        # W_enc is shape (d_out, d_in), acts is (batch, d_out)
        # ans: (batch, d_in)
        reconstruction = torch.matmul(acts, self.W_enc) + self.b_dec
        return reconstruction

    def forward(self, x):
        acts = self.encode(x)
        x_reconstructed = self.decode(acts)
        return x_reconstructed, acts

class SAETrainer:
    def __init__(self, sae, l1_penalty=1e-3, learning_rate=1e-3, patience=5):
        self.sae = sae
        self.l1_penalty = l1_penalty
        self.lr = learning_rate
        self.optimizer = torch.optim.Adam(self.sae.parameters(), lr=learning_rate)
        self.patience = patience
        self.metrics = {"loss": [], "l2_loss": [], "l1_loss": []}
        
    def train(self, activations_tensor, epochs=50, batch_size=2048, device="cpu"):
        self.sae.to(device)
        # We just shuffle and train. Early stopping tracks train loss. You can optionally split to validation.
        # For simplicity we'll split 90-10
        dataset_size = len(activations_tensor)
        train_size = int(0.9 * dataset_size)
        val_size = dataset_size - train_size
        
        train_dataset = TensorDataset(activations_tensor[:train_size])
        val_dataset = TensorDataset(activations_tensor[train_size:])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            self.sae.train()
            epoch_loss = 0.0
            epoch_l2 = 0.0
            epoch_l1 = 0.0
            
            for batch in train_loader:
                x = batch[0].to(device)
                
                self.optimizer.zero_grad()
                x_hat, h = self.sae(x)
                
                l2_loss = torch.mean((x - x_hat) ** 2)
                l1_loss = torch.mean(torch.sum(torch.abs(h), dim=-1)) * self.l1_penalty
                loss = l2_loss + l1_loss
                
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item() * len(x)
                epoch_l2 += l2_loss.item() * len(x)
                epoch_l1 += l1_loss.item() * len(x)
                
            # validation logic
            self.sae.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    x = batch[0].to(device)
                    x_hat, h = self.sae(x)
                    val_l2_loss = torch.mean((x - x_hat) ** 2)
                    val_l1_loss = torch.mean(torch.sum(torch.abs(h), dim=-1)) * self.l1_penalty
                    val_loss += (val_l2_loss + val_l1_loss).item() * len(x)
                    
            val_loss /= val_size
            train_loss = epoch_loss / train_size
            
            self.metrics["loss"].append(train_loss)
            self.metrics["l2_loss"].append(epoch_l2 / train_size)
            self.metrics["l1_loss"].append(epoch_l1 / train_size)
            
            print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.sae.state_dict(), "best_sae_model.pt")
                print(" -> Saving best model!")
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print("Early stopping triggered.")
                    break
        
        print("Training complete. Best Validation Loss:", best_val_loss)
        self.sae.load_state_dict(torch.load("best_sae_model.pt"))
        
    def plot_metrics(self):
        plt.figure(figsize=(10, 5))
        plt.plot(self.metrics["loss"], label="Total Loss")
        plt.plot(self.metrics["l2_loss"], label="Reconstruction Loss")
        plt.plot(self.metrics["l1_loss"], label="L1 Regularization Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("SAE Training Metrics")
        plt.savefig("sae_metrics.png")
        plt.close()
