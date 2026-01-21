import torch
from mnist_ae import ConvVAE
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import datasets, transforms
from model import Model

# For VAE, might be a good idea to have some sort of order in the VAE space
# Aka, for t = 0, center around the mean. For t = 1, center around the hypersphere of radius 1, etc. 
# Good for organization at least $\to$ the entire idea is to 
# seperate the space of the "initial" distribution and "final" distribution

# might need conditional. Think that you need to train a bus to go from one random station to another. 
#  for now, training the conditional probability
# The neural network must navigate to that one random station to another.
# However, if we enforce organization (aka, you can get to Station 1, Station 2, etc. in a linear fashion),
# we can do some more optimization special interesting things.

######################## Data ###########################3
def get_digit_loader(dataset, digit):
    indices = [i for i, label in enumerate(dataset.targets) if label == digit]
    return Subset(dataset, indices)

class FlowMatchingDataset(Dataset):
    def __init__(self, vae):
        self.target_dataset = datasets.MNIST(
            root='./data', train=True, transform=transforms.ToTensor(), download=True
        )

        self.vae = vae

    def __len__(self):
        return len(self.target_dataset)

    def __getitem__(self, idx:int):
        # 1. Sample data example z from the dataset
        z, digit = self.target_dataset[idx]

        # ensure this goes in the CPU
        with torch.no_grad():
            z = self.vae.encode(z, use_mu=False).detach() # [1, 64]
            
        # create random timestamp t ~ Unif[0,1]
        timestamp = torch.rand(1)
        
        # create random noise with the shape of z
        eps = torch.randn_like(z)
        
        # create x
        x = timestamp * z + (1 - timestamp) * eps
       
        return x, (z - eps), timestamp, digit

#################### Training #################### 

# helper function 
def print_summary (t): 
    print(f"Min: {t.min().item():.4f} | Avg: {t.abs().mean().item():.4f} | Max: {t.max().item():.4f} | Std: {t.std().item():.4f}")

# Train function
def train_flowmatching (model, train_loader, optimizer, epoch, device):
    model.train()
    train_loss = 0
    mse = torch.nn.MSELoss()
    
    for batch_idx, (data, z, t, digit) in enumerate(train_loader):
        # Put all the data in the device
        data = data.to(device)
        z = z.to(device)
        t = t.to(device)
        digit = digit.to(device)

        optimizer.zero_grad()

        # forward pass
        pred = model(data, t, digit)

        # Calculate loss 
        loss = mse(pred, z)

        # backward pass
        loss.backward()
        train_loss += loss.item()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader)}'
                  f' ({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}')
    
    print(f'====> Epoch: {epoch} Average loss: {train_loss / len(train_loader):.4f}')

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LATENT_DIM = 64
    LR = 3e-4
    EPOCHS = 10
    BATCH_SIZE = 32
    vae = ConvVAE(latent_dim=LATENT_DIM, device="cpu") # always put vae on cpu

    # Load VAE
    with open("./model.pth", "rb") as f:
        vae.load_state_dict(torch.load(f))
    vae.eval()

    # set optimizer
    model = Model(LATENT_DIM, device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    dataset = FlowMatchingDataset(vae)
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # run trainineg
    for epoch in range(1, EPOCHS + 1):
        print()
        print("=" * 20 + f" Epoch: {epoch} " + "=" * 20)
        
        train_flowmatching(model, data_loader, optimizer, epoch, device)
            
        with open("./flow_model.pth", "wb") as f:
            torch.save(model.state_dict(), f)