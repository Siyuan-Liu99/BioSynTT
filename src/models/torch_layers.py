import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Type, Union
import torch as th
from stable_baselines3.common.utils import get_device

# 100+20+20+10 = 150
# syn 100 20 20 10
# act 210 24 39 2 

class SepMlpExtractor(nn.Module):

    def __init__(
        self,
        feature_dim: int,
        net_arch: Union[List[int], Dict[str, List[int]]],
        activation_fn: Type[nn.Module],
        device: Union[th.device, str] = "auto",
    ) -> None:
        super().__init__()
        device = get_device(device)
        policy_net: List[nn.Module] = []
        value_net: List[nn.Module] = []
        last_layer_dim_pi = feature_dim
        last_layer_dim_vf = feature_dim

        # save dimensions of layers in policy and value nets
        if isinstance(net_arch, dict):
            # Note: if key is not specified, assume linear network
            pi_layers_dims = net_arch.get("pi", [])  # Layer sizes of the policy network
            vf_layers_dims = net_arch.get("vf", [])  # Layer sizes of the value network
        else:
            pi_layers_dims = vf_layers_dims = net_arch

        # Build the policy network
        for curr_layer_dim in pi_layers_dims:
            policy_net.append(nn.Linear(last_layer_dim_pi, curr_layer_dim))
            policy_net.append(activation_fn())
            last_layer_dim_pi = curr_layer_dim
        back_layer_dim_pi = pi_layers_dims[-2]
        # If the last layer of the policy network is 150, split it into two networks
        if last_layer_dim_pi == 150:
            policy_net = policy_net[:-2]  # Remove the last layer and activation
            self.policy_net_1 = nn.Linear(back_layer_dim_pi, 100).to(device)  # First network:  150 -> 100
            self.policy_net_2 = nn.Linear(back_layer_dim_pi, 20).to(device)   # Second network: 150 -> 20
            self.policy_net_3 = nn.Linear(back_layer_dim_pi, 20).to(device)   # Third network:  150 -> 20
            self.policy_net_4 = nn.Linear(back_layer_dim_pi, 10).to(device)   # Fourth network: 150 -> 10
            self.policy_net = nn.Sequential(*policy_net).to(device)  # The rest of the policy network
        else:
            self.policy_net = nn.Sequential(*policy_net).to(device)

        # Build the value network
        for curr_layer_dim in vf_layers_dims:
            value_net.append(nn.Linear(last_layer_dim_vf, curr_layer_dim))
            value_net.append(activation_fn())
            last_layer_dim_vf = curr_layer_dim
        back_layer_dim_vf = pi_layers_dims[-2]
        # If the last layer of the value network is 150, split it into two networks
        if last_layer_dim_vf == 150:
            value_net = value_net[:-2]  # Remove the last layer and activation
            self.value_net_1 = nn.Linear(back_layer_dim_vf, 100).to(device)  # First network: 150 -> 100
            self.value_net_2 = nn.Linear(back_layer_dim_vf, 20).to(device)  # Second network: 150 -> 20
            self.value_net_3 = nn.Linear(back_layer_dim_vf, 20).to(device)  # Third network: 150 -> 20
            self.value_net_4 = nn.Linear(back_layer_dim_vf, 10).to(device)  # Fourth network: 150 -> 10
            self.value_net = nn.Sequential(*value_net).to(device)  # The rest of the value network
        else:
            self.value_net = nn.Sequential(*value_net).to(device)

        # Save dim, used to create the distributions
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf

    def forward(self, features: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        :return: latent_policy, latent_value of the specified network.
            If all layers are shared, then ``latent_policy == latent_value``
        """
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        if self.latent_dim_pi == 150:
            # Pass through the policy network
            hidden = self.policy_net(features)
            # Split into two networks and concatenate
            output_1 = self.policy_net_1(hidden)
            output_2 = self.policy_net_2(hidden)
            output_3 = self.policy_net_3(hidden)
            output_4 = self.policy_net_4(hidden)
            return torch.cat([output_1, output_2, output_3, output_4], dim=-1)
        else:
            return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        if self.latent_dim_vf == 150:
            # Pass through the value network
            hidden = self.value_net(features)
            # Split into two networks and concatenate
            output_1 = self.value_net_1(hidden)
            output_2 = self.value_net_2(hidden)
            output_3 = self.value_net_3(hidden)
            output_4 = self.value_net_4(hidden)
            return torch.cat([output_1, output_2, output_3, output_4], dim=-1)
        else:
            return self.value_net(features)