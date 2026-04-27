from stable_baselines3.common.preprocessing import get_action_dim
from src.models.distributions import (
    BioSynNoiseDistribution,
    SepBioSynNoiseDistribution, 
    BioSynStateDependentNoiseDistribution,
)
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from stable_baselines3.common.policies import ActorCriticPolicy
from src.models.torch_layers import SepMlpExtractor
import torch
from typing import Any, Optional, Union, Tuple
from torch import nn
from stable_baselines3.common.utils import zip_strict
 
class BioSynActorCriticPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        std_clip=(1e-3, 10),
        expln_eps=1e-6,
        std_reg=0,
        alpha=1,
        use_BioSyn=True,
        sep_perturb = True,
        sep_mlp = False,
        **kwargs
    ):
        self.sep_mlp = sep_mlp
        self.sep_perturb = sep_perturb 
        self.use_BioSyn = use_BioSyn
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)


        if self.use_BioSyn:
            print("\nBioSyn Perturb")
            if self.use_sde:
                self.dist_kwargs.update(
                    {
                        "epsilon": expln_eps,
                        "std_clip": std_clip,
                        "std_reg": std_reg,
                        "alpha": alpha,
                    }
                )
                self.action_dist = BioSynStateDependentNoiseDistribution(
                    get_action_dim(self.action_space), **self.dist_kwargs
                )
            else:
                if self.sep_mlp:
                    self.action_dist = SepBioSynNoiseDistribution(
                    get_action_dim(self.action_space),
                    sep_perturb = self.sep_perturb
                    )
                else:
                    self.action_dist = BioSynNoiseDistribution(
                        get_action_dim(self.action_space)
                    )
            self._build(lr_schedule)
    
    def _build_mlp_extractor(self) -> None:
        if self.sep_mlp:
            self.mlp_extractor = SepMlpExtractor(
                self.features_dim,
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                device=self.device,
            )
        else:
            super()._build_mlp_extractor()
            
# syn 100 20 20 10
# act 210 24 39 2 
class BioSynRecurrentActorCriticPolicy(RecurrentActorCriticPolicy):
    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        std_clip=(1e-3, 10),
        expln_eps=1e-6,
        std_reg=0,
        alpha=1,
        use_BioSyn=True,
        sep_perturb = True,
        sep_mlp = False,
        **kwargs
    ):
        self.sep_mlp = sep_mlp
        self.sep_perturb = sep_perturb 
        self.use_BioSyn = use_BioSyn

        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        if use_BioSyn:
            print("\nBioSyn Perturb\n")
            if self.use_sde:
                self.dist_kwargs.update(
                    {
                        "epsilon": expln_eps,
                        "std_clip": std_clip,
                        "std_reg": std_reg,
                        "alpha": alpha,
                    }
                )
                self.action_dist = BioSynStateDependentNoiseDistribution(
                    get_action_dim(self.action_space), **self.dist_kwargs
                )
            else:
                if self.sep_mlp:
                    self.action_dist = SepBioSynNoiseDistribution(
                    get_action_dim(self.action_space),
                    )
                else:
                    self.action_dist = BioSynNoiseDistribution(
                        get_action_dim(self.action_space)
                    )
            self._build(lr_schedule)
    
    def _build_mlp_extractor(self) -> None:
        if self.sep_mlp:
            self.mlp_extractor = SepMlpExtractor(
                self.lstm_output_dim,
                net_arch=self.net_arch,
                activation_fn=self.activation_fn,
                device=self.device,
            )
        else:
            super()._build_mlp_extractor()

