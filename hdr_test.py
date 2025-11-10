import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

# Configuration
n_samples = 100000
batch_size = 1024
n_epochs = 500
lr = 0.001
dim = 28*28
n_aux = 5

# Create results folder
results_dir = "results"
os.makedirs(results_dir, exist_ok=True)

# Generate 2D data
def generate_data():
    mean1 = -1 * np.ones(dim)
    cov1 = np.eye(dim)
    mean2 = 1 * np.ones(dim)
    cov2 = np.eye(dim)
    
    p_samples = np.random.multivariate_normal(mean1, cov1, n_samples)
    q_samples = np.random.multivariate_normal(mean2, cov2, n_samples)
    
    p_samples = torch.Tensor(p_samples)
    q_samples = torch.Tensor(q_samples)
    
    aux_samples = []
    alphas = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    for i in range(n_aux):
        alpha = alphas[i]
        aux_sample = alpha * p_samples + (1 - alpha) * q_samples
        aux_samples.append(aux_sample)
    
    aux_samples = torch.cat(aux_samples)
    X = torch.cat([p_samples, q_samples, aux_samples])
    y = torch.cat([
        torch.zeros(n_samples),
        torch.ones(n_samples),
        torch.arange(2, 2 + n_aux).repeat(n_samples)
    ]).long()
    
    indices = torch.randperm(X.shape[0])
    return X[indices], y[indices]

class RatioCritic(nn.Module):
    def __init__(self, dim_input, dim_output, dropout=0.25):
        super(RatioCritic, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.activation = nn.Softplus()
        self.critic = nn.Sequential(
            nn.Linear(dim_input, 500),
            self.activation,
            self.dropout,
            nn.Linear(500, 100),
            self.activation,
            self.dropout,
            nn.Linear(100, dim_output)
        )
    
    def forward(self, x):
        return self.critic(x)
    
    def log_ratio(self, x):
        logits = self(x)
        return logits[:, 0] - logits[:, 1]

# Training setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = RatioCritic(dim, n_aux + 2).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()
X, y = generate_data()
dataset = torch.utils.data.TensorDataset(X, y)
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Training loop
losses = []
for epoch in range(n_epochs):
    epoch_loss = 0
    for batch_X, batch_y in loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        logits = model(batch_X)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    losses.append(epoch_loss / len(loader))
    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch + 1}/{n_epochs}, Loss: {losses[-1]:.4f}')

# Save loss plot
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.savefig(os.path.join(results_dir, "training_loss.png"))
plt.close()

# Validation
n_val_samples = 100000
X_val = np.random.multivariate_normal(np.zeros(dim), np.eye(dim), n_val_samples)
X_val = torch.Tensor(X_val).to(device)

mean1 = -1 * np.ones(dim)
cov1 = np.eye(dim)
mean2 = 1 * np.ones(dim)
cov2 = np.eye(dim)

p_log_density = multivariate_normal.logpdf(X_val.cpu().numpy(), mean=mean1, cov=cov1)
q_log_density = multivariate_normal.logpdf(X_val.cpu().numpy(), mean=mean2, cov=cov2)
true_log_ratios = p_log_density - q_log_density

with torch.no_grad():
    estimated_log_ratios = model.log_ratio(X_val).cpu().numpy()

# Save histogram plot
plt.figure(figsize=(10, 5))
plt.hist(true_log_ratios, bins=50, alpha=0.5, label="True Log Density Ratio", density=True)
plt.hist(estimated_log_ratios, bins=50, alpha=0.5, label="Estimated Log Density Ratio", density=True)
plt.xlabel("Log Density Ratio")
plt.ylabel("Frequency")
plt.legend()
plt.title("Comparison of True and Estimated Log Density Ratios")
plt.savefig(os.path.join(results_dir, "density_ratio_comparison.png"))
plt.close()

print(f"Results saved in {results_dir}")
