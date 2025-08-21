import gymnasium as gym
from core import VPGAgent
from config import ConfigManager
import logging
import torch
import numpy as np

def to_tensor(nparr_list, config):
    result = []
    for nparr in nparr_list:
        if isinstance(nparr, np.ndarray):
            result.append(torch.tensor(nparr, dtype=config.torch_type, device=config.device))
        else:
            result.append(nparr)
    return result

def train(config, logger):
    # Initialise the environment
    env = gym.make_vec("LunarLander-v3", 
                       render_mode="human",
                       num_envs=1,
                       max_episode_steps=600)
    
    config.env_cfg.obs_space = env.single_observation_space.shape[0]
    config.env_cfg.action_space = env.single_action_space.n
    
    agent = VPGAgent(config=config)
    agent.load("checkpoints/500.pth")

    for epoch in range(config.training_cfg.max_epoch):
        # Reset the environment to generate the first observation
        observations, info = env.reset() 
        observations = to_tensor([observations], config)[0]
        for _ in range(config.training_cfg.max_step_per_epoch):
            # this is where you would insert your policy
            actions, probs = agent.act(observations)

            # step (transition) through the environment with the action
            # receiving the next observation, reward and if the episode has terminated or truncated
            observations, rewards, terminated, truncated, info = to_tensor(env.step(actions.detach().cpu().numpy()), config)

            
if __name__ == "__main__":
    config = ConfigManager()
    logger = logging.getLogger("vpg")
    logging.basicConfig(level=logging.DEBUG)
    train(config, logger)
                