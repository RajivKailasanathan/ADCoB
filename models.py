import torch
import torch.nn as nn


class Critic(nn.Module):
    """A critic model using a classical network"""

    def __init__(self, in_features):
        super(Critic, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(in_features=128, out_features=256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(in_features=256, out_features=1),
        )

    def forward(self, x):
        x = x.to(torch.float32)
        batch_size = x.shape[0]
        x = x.reshape(batch_size, -1)
        return self.net(x)


class Generator(nn.Module):
    """A generator neural network model"""

    def __init__(self, latent_dim, condition_dim, n_columns, output_dim):
        super(Generator, self).__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.n_columns = n_columns

        self.net = nn.Sequential(
            nn.Linear(in_features=latent_dim+condition_dim*n_columns, out_features=128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(in_features=128, out_features=256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(in_features=256, out_features=output_dim*n_columns),
        )

    def forward(self, latent, x):
        condition_tensor = x[:,:self.condition_dim,:]
        batch_size = condition_tensor.shape[0]
        condition = condition_tensor.reshape(batch_size, -1)
        input_tensor = torch.cat((latent, condition), dim=1)
        output_tensor = self.net(input_tensor)
        output_tensor = output_tensor.reshape(batch_size, -1, self.n_columns)
        return torch.cat((condition_tensor, output_tensor), dim=1)
