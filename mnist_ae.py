## 99% ChatGPTed btw
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from torchvision.utils import save_image

class ConvVAE(nn.Module):
    def __init__(self, latent_dim, device):
        super(ConvVAE, self).__init__()
        self.device = device
        
        # Encoder: 28x28 -> Latent Space
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, stride=2, padding=1), # 14x14
            nn.ReLU(),
            nn.Conv2d(4, 8, kernel_size=3, stride=2, padding=1), # 7x7
            nn.ReLU(),
            nn.Flatten()
        )

        # Latent space distribution parameters
        self.fc_mu = nn.Linear(8 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(8 * 7 * 7, latent_dim)
        
        # Decoder input
        self.decoder_input = nn.Linear(latent_dim, 8 * 7 * 7)
        
        # Decoder: Latent Space -> 28x28
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (8, 7, 7)),
            nn.ConvTranspose2d(8, 4, kernel_size=3, stride=2, padding=1, output_padding=1), # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(4, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # 28x28
            nn.Sigmoid() # Scale pixels to [0, 1]
        )
        
        self.to(device)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Encode
        encoded = self.encoder(x)
        
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)
        
        # Sample
        z = self.reparameterize(mu, logvar)
        
        # Decode
        z = self.decoder_input(z)
        reconstruction = self.decoder(z)
        
        return reconstruction, mu, logvar

    def encode (self, x, use_mu=False):
        # Encode
        encoded = self.encoder(x.unsqueeze(0))

        # get mu and logvar
        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        # Sample
        if use_mu:
            return mu
        else:
            z = self.reparameterize(mu, logvar)
            return z

    def decode (self, latent):
        z = self.decoder_input(latent)
        reconstruction = self.decoder(z)
        return reconstruction

def loss_function(recon_x, x, mu, logvar):
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')

    # KL Divergence formula
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) 

    ############ CHANGE THIS ############ 
    return BCE + KLD

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_data_loaders(batch_size=32):
    # MNIST Dataset
    train_dataset = datasets.MNIST(
        root='./data', train=True, transform=transforms.ToTensor(), download=True
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, transform=transforms.ToTensor()
    )

    # Data Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def train_vae(model, train_loader, optimizer, epoch, device):
    model.train()
    train_loss = 0
    mse = torch.nn.MSELoss()
    
    for batch_idx, (data, digit) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()

        #print(digit) 
        #exit(0)

        # Forward pass
        recon_batch, mu, logvar = model(data)
        
        # Calculate loss
        loss = loss_function(recon_batch, data, mu, logvar)
        
        # Backward pass
        loss.backward()
        train_loss += loss.item()
        optimizer.step()
        
        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}'
                  f' ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item() / len(data):.6f}'
                  f' \tMSE: {mse(recon_batch, data).item():.4f} \t Mu average: {mu.abs().mean().item():.4f}')

    print(f'====> Epoch: {epoch} Average loss: {train_loss / len(train_loader.dataset):.4f}')

def test_and_save_images(model, test_loader, device, num_images=8, output_dir="results"):
    # Create directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    model.eval() # Set model to evaluation mode
    
    with torch.no_grad(): # No need to track gradients for testing
        # Get one batch of test images
        data, _ = next(iter(test_loader))
        data = data.to(device)
        
        # Select the first 'num_images' from the batch
        data = data[:num_images]
        
        # Forward pass
        #print(data.shape)
        reconstructed, mu, logvar = model(data)
        
        # Save Original Images
        # We use 'nrow' to save them in a single row for easy comparison
        save_image(data.cpu(), f"{output_dir}/original.png", nrow=num_images)
        
        # Save Reconstructed Images
        save_image(reconstructed.cpu(), f"{output_dir}/reconstructed.png", nrow=num_images)
        
    print(f"Images saved successfully to the '{output_dir}' folder.")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 64
    LR = 1e-3
    EPOCHS = 10
    model = ConvVAE(device=device, latent_dim=LATENT_DIM)

    # Initialize Model and Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    train_loader, test_loader = get_data_loaders()

    # Run Training
    for epoch in range(1, EPOCHS + 1):
        print("=" * 20 + f" Epoch: {epoch} " + "=" * 20)
        train_vae(model, train_loader, optimizer, epoch, device)
            
        with open("./model.pth", "wb") as f:
            torch.save(model.state_dict(), f)
            
    # Test        
    _, test_loader = get_data_loaders()
    test_and_save_images(model, test_loader, device)