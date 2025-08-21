from dataclasses import dataclass 
import torch

@dataclass
class AgentConfig:
    learning_rate = 5e-4

@dataclass
class EnvConfig:
    num_envs = 100
    max_episode_steps = 600
    obs_space = None
    action_space = None
    gamma = 0.99

@dataclass
class PolicyConfig:
    pass

@dataclass
class TrainingConfig:
    max_epoch = 5000
    max_step_per_epoch = 1000
    save_period = 100
    save_folder = "checkpoints"

@dataclass 
class BufferConfig:
    pass

@dataclass
class ConfigManager:
    agent_cfg = AgentConfig()
    env_cfg = EnvConfig()
    policy_cfg = PolicyConfig()
    training_cfg = TrainingConfig()
    buffer_cfg = BufferConfig()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = 1e-8
    torch_type = torch.float32
    
if __name__ == "__main__":
    config = ConfigManager()
    print(config.agentCfg.num_envs)  # Example usage