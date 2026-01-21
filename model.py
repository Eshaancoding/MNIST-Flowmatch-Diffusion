import torch
import torch.nn as nn
import torch.nn.functional as F
import math

##################### Model ##################### 
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim, scale=1.0):
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.ff(x))

class Model (nn.Module):
    def __init__(self, latent_dim, device, hidden_dim=512, num_layers=3):
        super().__init__()
        self.latent_dim = latent_dim
        self.device = device
        
        # 1. Smarter Time Embedding
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        
        # 2. Smarter Class Embedding
        self.label_emb = nn.Embedding(10, hidden_dim)

        # 3. Input Projection
        self.input_proj = nn.Linear(latent_dim, hidden_dim)

        # 4. Deep Residual Network
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_layers)
        ])

        # 5. Output Projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim)
        )
        
        self.to(device)
        self.time_mlp.to(device)

    def forward(self, x, t, digit):
        # Embed inputs
        t_emb = self.time_mlp(t)            # [Batch, Hidden]
        l_emb = self.label_emb(digit)       # [Batch, Hidden]
        x_emb = self.input_proj(x)          # [Batch, Hidden]

        # Combine conditioning (simple addition is standard in Diffusion)
        h = x_emb + t_emb + l_emb.unsqueeze(1)
        
        # Process through blocks
        for block in self.blocks:
            h = block(h)
            
        return self.output_proj(h)

    def sample (self, digit, n=50):
        # Same Euler sampling, but using the new forward pass
        x_t = torch.randn((1, self.latent_dim)).to(self.device) # Note: squeezed dim
        digit_tensor = torch.tensor([digit]).to(self.device)
        
        with torch.no_grad():
            h = 1.0 / n
            t = 0.0
            for i in range(n):
                # Expand t to batch size of 1
                t_tensor = torch.tensor([t]).to(self.device)
                
                # Flow Matching ODE step
                velocity = self.forward(x_t, t_tensor, digit_tensor).squeeze(0)
                x_t += h * velocity
                t += h
                
        return x_t
    
    
    # Note that this assumes that the model is outputting epsilon (rather than the score function), or 
    def sample_diffusion (self, digit, omega=1, n=50):
        x_t = torch.randn((1, self.latent_dim)).to(self.device) # Note: squeezed dim
        digit_tensor = torch.tensor([digit]).to(self.device)
        
        with torch.no_grad():
            t = 0
            h = (1.0-t)/n
            for i in range(n):
                # assume very concrete; alpha_t = t, beta_t = 1 - t
                b_t = 1 - t 
                a_t = t
                deriv_b_t = -1 # derivative of b_t/a_t
                deriv_a_t = 1
                
                # go forward through neural network
                t_tensor = torch.tensor([t]).to(self.device)
                noise_pred = self.forward(x_t, t_tensor, digit_tensor).squeeze(0)
                
                # Update x_t 
                alpha_frac = torch.tensor(deriv_a_t / a_t)
                omega_t = math.sqrt(b_t) # set omega as sqrt(b_t) to control third term from variance exploding 
                eps = torch.randn((1, self.latent_dim)).to(self.device) # Note: squeezed dim

                dt_term = h * ( (deriv_b_t - b_t * alpha_frac - pow(omega_t,2) / (2 * b_t)) * noise_pred + alpha_frac * x_t)
                dw_term = math.sqrt(h) * omega_t * eps
                
                x_t += dt_term + dw_term 
                
                # update t
                t += h
        
            return x_t                
