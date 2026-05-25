from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionVAE(nn.Module):
    def __init__(self, image_channels: int = 3, latent_dim: int = 32) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(256 * 6 * 6, latent_dim)
        self.fc_logvar = nn.Linear(256 * 6 * 6, latent_dim)
        self.decoder_input = nn.Linear(latent_dim, 256 * 6 * 6)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (256, 6, 6)),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, image_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.decoder_input(z)
        return self.decoder(h)


class MemoryRNN(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int, num_layers: int = 1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        h: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x = torch.cat([z, a], dim=-1)
        out, h_next = self.lstm(x, h)
        return out, h_next

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
        )


class MixtureHead(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, num_gaussians: int) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_gaussians = num_gaussians
        self.fc_pi = nn.Linear(hidden_dim, num_gaussians)
        self.fc_mu = nn.Linear(hidden_dim, num_gaussians * latent_dim)
        self.fc_sigma = nn.Linear(hidden_dim, num_gaussians * latent_dim)

    def forward(self, rnn_out: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tau = torch.tensor(temperature, device=rnn_out.device, dtype=rnn_out.dtype)
        logits = self.fc_pi(rnn_out) / tau
        pi = F.softmax(logits, dim=-1).clamp_min(1e-12)
        mu = self.fc_mu(rnn_out)
        sigma = self.fc_sigma(rnn_out)
        batch, seq, _ = rnn_out.shape
        mu = mu.view(batch, seq, self.num_gaussians, self.latent_dim)
        sigma = sigma.view(batch, seq, self.num_gaussians, self.latent_dim)
        sigma = (torch.exp(sigma) + 1e-12) * torch.sqrt(tau)
        return pi, mu, sigma


class MDNRNN(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int, hidden_dim: int, num_gaussians: int) -> None:
        super().__init__()
        self.rnn = MemoryRNN(latent_dim, action_dim, hidden_dim)
        self.mdn = MixtureHead(latent_dim, hidden_dim, num_gaussians)

    def forward(
        self,
        z: torch.Tensor,
        a: torch.Tensor,
        temperature: float = 1.0,
        h: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        rnn_out, h_next = self.rnn(z, a, h)
        pi, mu, sigma = self.mdn(rnn_out, temperature)
        return pi, mu, sigma, h_next


def sample_mixture(pi: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    comp_idx = torch.multinomial(pi.view(-1), 1).item()
    selected_mu = mu[0, 0, comp_idx]
    selected_sigma = sigma[0, 0, comp_idx]
    noise = torch.randn_like(selected_mu)
    return selected_mu + selected_sigma * noise


class LinearController(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 3) -> None:
        super().__init__()
        self.model = nn.Sequential(nn.Linear(state_dim, action_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.model(x)
        steer = torch.tanh(raw[:, 0:1])
        gas = torch.sigmoid(raw[:, 1:2])
        brake = torch.sigmoid(raw[:, 2:3]) * 0.8
        brake = brake * (1 - gas)
        return torch.cat([steer, gas, brake], dim=1)
