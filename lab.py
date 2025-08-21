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
                       #render_mode="human",
                       num_envs=config.env_cfg.num_envs,
                       max_episode_steps=config.env_cfg.max_episode_steps)
    
    config.env_cfg.obs_space = env.single_observation_space.shape[0]
    config.env_cfg.action_space = env.single_action_space.n
    
    agent = VPGAgent(config=config)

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
            agent.buffer.add(probs, rewards, terminated, truncated)

        agent.update_policy()
        agent.buffer.reset(config=config)
        logger.info(f"Epoch {epoch + 1}/{config.training_cfg.max_epoch} completed.")

        if (epoch + 1) % config.training_cfg.save_period == 0 or epoch == config.training_cfg.max_epoch - 1:
            agent.save(config.training_cfg.save_folder, epoch + 1)
            logger.info(f"Model saved at epoch {epoch + 1}.")

            
if __name__ == "__main__":
    config = ConfigManager()
    logger = logging.getLogger("vpg")
    logging.basicConfig(level=logging.DEBUG)
    train(config, logger)
                