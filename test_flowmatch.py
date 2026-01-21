from re import A
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image
from mnist_ae import ConvVAE
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms
from mnist_ae import ConvVAE
from flowmatch import FlowMatchingModel

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 64

    # load VAE
    vae = ConvVAE(LATENT_DIM, device)
    with open("./model.pth", "rb") as f:
        vae.load_state_dict(torch.load(f))
    vae.eval()
    
    # load flow matching model
    model = FlowMatchingModel(LATENT_DIM, device)
    with open("./flow_model.pth", "rb") as f:
        model.load_state_dict(torch.load(f))
    model.eval()

    total = []
    for i in range(10):
        x_latent = model.sample(digit=i, n=50)
        x_image = vae.decode(x_latent)
        total.append(x_image)
    total = torch.cat(total, dim=0).cpu()
    save_image(total, f"./results/sampled.png", nrow=10)
    
    print("Saved images")