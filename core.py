import gymnasium as gym
from config import PolicyConfig, EnvConfig, AgentConfig, TrainingConfig, ConfigManager, BufferConfig
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

class Policy(nn.Module):
    def __init__(self, config: ConfigManager = ConfigManager()):
        super(Policy, self).__init__()
        self.net = nn.Sequential(nn.Linear(config.env_cfg.obs_space, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, 128),
                                 nn.ReLU(),
                                 nn.Linear(128, 256),
                                 nn.ReLU(),
                                 nn.Linear(256, 128),
                                 nn.ReLU(),
                                 nn.Linear(128, 64),
                                 nn.ReLU(),
                                 nn.Linear(64, config.env_cfg.action_space))
    
    def forward(self, obs):
        return self.net(obs)
     

class Buffer():
    def __init__(self, config: ConfigManager = ConfigManager()):
        self.reset(config)
        self.gamma = torch.ones_like(self.coefficients,
                                     dtype=config.torch_type,
                                     device=config.device) * config.env_cfg.gamma
    
    def add(self, probs, rewards, terminated, truncated):
        # calculate rewards
        self.rewards = self.rewards + rewards * self.coefficients

        # calculate log probabilities
        self.log_prob = self.log_prob + torch.log(probs + 1e-8)
        
        # create masks for ends
        ends = terminated.to(torch.bool) | truncated.to(torch.bool)
        pos_mask = ends
        neg_mask = ~ends
        
        # update total episode and loss sum
        self.total_eps += ends.sum().item()
        self.loss_sum = self.loss_sum + (self.log_prob[pos_mask]*self.rewards[pos_mask]).sum()
        
        # reset rewards and log_prob
        self.rewards = self.rewards * neg_mask 
        self.log_prob = self.log_prob * neg_mask
        
        # update coefficients
        self.coefficients[pos_mask] = 1.
        self.coefficients[neg_mask] = self.coefficients[neg_mask] * self.gamma[neg_mask]
    
    def get_loss(self):
        return - self.loss_sum / (self.total_eps + 1e-8)
    
    def reset(self, config):
        self.coefficients = torch.ones(config.env_cfg.num_envs, 
                                       dtype=config.torch_type,
                                       device=config.device)
        self.rewards = torch.zeros_like(self.coefficients,
                                        dtype=config.torch_type,
                                        device=config.device)
        self.log_prob = torch.zeros_like(self.coefficients,
                                         dtype=config.torch_type,
                                         device=config.device)
        self.loss_sum = torch.tensor(0., dtype=config.torch_type, device=config.device)
        self.total_eps = 0.


class VPGAgent():
    def __init__(self, config: ConfigManager = ConfigManager()):
        self.buffer = Buffer(config=config)
        self.policy = Policy(config=config).to(config.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.agent_cfg.learning_rate)
        
    def save(self, save_folder, epoch):
        torch.save(self.policy.state_dict(), save_folder + "/" + str(epoch) + ".pth")
    
    def load(self, ckpt_path):
        self.policy.load_state_dict(torch.load(ckpt_path))
        
    def update_policy(self):
        loss = self.buffer.get_loss()
        loss.backward()
        
        nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.)
        self.optimizer.step()
        self.optimizer.zero_grad() 
    
    def act(self, obs):
        logits = self.policy(obs)
        probs = torch.softmax(logits, dim=-1)
        actions = Categorical(probs=probs).sample()
        return actions, probs[torch.arange(0, probs.shape[0]), actions]
    