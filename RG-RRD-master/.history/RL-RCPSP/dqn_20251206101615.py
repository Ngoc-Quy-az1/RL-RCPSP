# DQN training cho RCPSP
import os
import random
import time
import collections
from Params import args
from model.dqn_agent import DQNAgent
from rcpsp_simulator.normal_env import Normal_environment
from DataLoader import Dataloader
from dataset_info import *
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import copy
from test_funcs.compute_greedy_makespan import greedy_average_makespan
from tqdm import tqdm


# Replay Buffer cho DQN
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = collections.deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


def make_env(n_env, adj, fea, resource, variant):
    all_env = []
    all_ini_state = []
    for i in range(n_env):
        env = Normal_environment()
        ini_state = env.reset(adj, fea, resource, variant)
        all_env.append(env)
        all_ini_state.append(ini_state)
    return all_env, all_ini_state


# DQN parameters
dqn_args = {
    'replay_buffer_size': 100000,
    'batch_size': 64,
    'gamma': 1.0,
    'epsilon_start': 1.0,
    'epsilon_end': 0.01,
    'epsilon_decay': 0.995,
    'target_update_freq': 100,
    'learning_rate': 1e-4,
    'update_freq': 4,  # Update Q-network mỗi N steps
}

# Tạo tên file unique để tránh conflict
import os
log_dir = f"runs/dqn_{args.use_dataset}_{int(time.time())}_normal"
os.makedirs(log_dir, exist_ok=True)
writer = SummaryWriter(log_dir)
writer.add_text(
    "hyperparameters",
    "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in {**vars(args), **dqn_args}.items()])),
)

# Seeding
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.deterministic = args.torch_deterministic

device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
print(f"Sử dụng device: {device}")

# Initialize dataset
repeat_times = args.repeat_times
if args.use_dataset == 'set_30':
    dataloader_train = Dataloader(train_set_30, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_30)
    dataloader_test = Dataloader(test_set_30)
elif args.use_dataset == 'set_60':
    dataloader_train = Dataloader(train_set_60, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_60)
    dataloader_test = Dataloader(test_set_60)
elif args.use_dataset == 'set_90':
    dataloader_train = Dataloader(train_set_90, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_90)
    dataloader_test = Dataloader(test_set_90)
elif args.use_dataset == 'set_120':
    dataloader_train = Dataloader(train_set_120, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_120)
    dataloader_test = Dataloader(test_set_120)
elif args.use_dataset == 'set_mix':
    dataloader_train = Dataloader(train_set_mix, repeat_times=repeat_times)
    dataloader_val = Dataloader(val_set_mix)
    dataloader_test = Dataloader(test_set_mix)

# Initialize environment
adj, fea, res, var = dataloader_train.read_instance(0)
envs, all_ini_states = make_env(args.num_envs, adj, fea, res, var)

# Initialize Q-network và target network
q_network = DQNAgent(
    num_layers=args.gnn_layer,
    learn_eps=False,
    num_mlp_layers_feature_extract=args.fea_extract_layer,
    num_mlp_layers_q=2,
    hidden_dim_q=32,
    input_dim=7,
    hidden_dim=64,
    neighbor_pooling_type='sum',
    device=device
).to(device)

target_network = DQNAgent(
    num_layers=args.gnn_layer,
    learn_eps=False,
    num_mlp_layers_feature_extract=args.fea_extract_layer,
    num_mlp_layers_q=2,
    hidden_dim_q=32,
    input_dim=7,
    hidden_dim=64,
    neighbor_pooling_type='sum',
    device=device
).to(device)

# Copy weights từ Q-network sang target network
target_network.load_state_dict(q_network.state_dict())
target_network.eval()

optimizer = optim.Adam(q_network.parameters(), lr=dqn_args['learning_rate'], eps=1e-5)

# Replay buffer
replay_buffer = ReplayBuffer(capacity=dqn_args['replay_buffer_size'])

# Training variables
epsilon = dqn_args['epsilon_start']
global_step = 0
start_time = time.time()
all_next_obs = copy.deepcopy(all_ini_states)
next_done = torch.zeros(args.num_envs).to(device)

# Tính số updates
num_updates = args.total_timesteps // (args.num_envs * dqn_args['update_freq'])

print('Bắt đầu training DQN!')
for update in tqdm(range(1, num_updates + 1)):
    # Collect experience
    for step in range(dqn_args['update_freq']):
        global_step += args.num_envs
        
        # Chọn actions cho tất cả environments
        all_actions = []
        all_states = copy.deepcopy(all_next_obs)
        new_all_next_obs = []
        new_all_dones = []
        
        for env_idx in range(args.num_envs):
            action, q_value = q_network.get_action(all_next_obs[env_idx], epsilon=epsilon)
            
            if action is None:
                # Nếu không có action hợp lệ, lấy instance mới
                adj, fea, res, var = dataloader_train.next_instance()
                next_obs = envs[env_idx].reset(adj, fea, res, var)
                new_all_next_obs.append(next_obs)
                new_all_dones.append(0)
                continue
            
            all_actions.append((env_idx, action))
            
            next_obs, reward, done = envs[env_idx].step(action)
            reward = -reward / 10  # Normalize reward giống PPO
            
            if done == 1:
                adj, fea, res, var = dataloader_train.next_instance()
                next_obs = envs[env_idx].reset(adj, fea, res, var)
            
            # Store experience
            replay_buffer.push(all_states[env_idx], action, reward, next_obs, done)
            
            new_all_next_obs.append(next_obs)
            new_all_dones.append(done)
        
        all_next_obs = new_all_next_obs
        next_done = torch.tensor(new_all_dones).to(device)
        
        # Update epsilon
        epsilon = max(dqn_args['epsilon_end'], epsilon * dqn_args['epsilon_decay'])
    
    # Train Q-network
    if len(replay_buffer) < dqn_args['batch_size']:
        continue
    
    # Sample batch từ replay buffer
    states, actions, rewards, next_states, dones = replay_buffer.sample(dqn_args['batch_size'])
    
    # Tính Q-values hiện tại (cần gradient)
    current_q_values = []
    valid_indices = []
    for idx, (state, action) in enumerate(zip(states, actions)):
        runable_nodes_idx = state[3]
        if action not in runable_nodes_idx or len(runable_nodes_idx) == 0:
            continue
        
        q_values = q_network.forward(state, runable_nodes_idx)
        action_idx = runable_nodes_idx.index(action)
        current_q_values.append(q_values[action_idx])
        valid_indices.append(idx)
    
    if len(current_q_values) == 0:
        continue
    
    current_q_values = torch.stack(current_q_values)
    
    # Tính target Q-values (không cần gradient)
    target_q_values = []
    for idx in valid_indices:
        next_state = next_states[idx]
        reward = float(rewards[idx])
        done = bool(dones[idx])
        
        if done:
            target_q_values.append(torch.tensor(reward, dtype=torch.float32).to(device))
        else:
            runable_nodes_idx = next_state[3]
            if len(runable_nodes_idx) == 0:
                target_q_values.append(torch.tensor(reward, dtype=torch.float32).to(device))
                continue
            
            with torch.no_grad():
                next_q_values = target_network.forward(next_state, runable_nodes_idx)
                max_next_q = torch.max(next_q_values)
                target_q = reward + dqn_args['gamma'] * max_next_q.item()
                target_q_values.append(torch.tensor(target_q, dtype=torch.float32).to(device))
    
    target_q_values = torch.stack(target_q_values)
    
    # Compute loss
    loss = nn.MSELoss()(current_q_values, target_q_values)
    
    # Optimize
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_network.parameters(), args.max_grad_norm)
    optimizer.step()
    
    # Update target network
    if update % dqn_args['target_update_freq'] == 0:
        target_network.load_state_dict(q_network.state_dict())
    
    # Logging
    writer.add_scalar("losses/q_loss", loss.item(), global_step)
    writer.add_scalar("charts/epsilon", epsilon, global_step)
    writer.add_scalar("charts/replay_buffer_size", len(replay_buffer), global_step)
    
    # Save model và test
    if update % 20 == 0:
        print('Đã lưu model DQN')
        save_model_name = 'saves/dqn_' + args.use_dataset + str(update) + '_' + \
                          str(args.gnn_layer) + str(args.fea_extract_layer) + str(time.time()) + '.pt'
        torch.save(q_network, save_model_name)
        
        # Test với greedy policy
        # Tạo một wrapper để test với DQN
        class DQNWrapper:
            def __init__(self, q_network):
                self.q_network = q_network
                self.device = q_network.device
            
            def get_action_and_value(self, state, greedy_test=False):
                action, q_value = self.q_network.get_action(state, epsilon=0.0, greedy_test=True)
                if action is None:
                    # Nếu không có action, trả về action đầu tiên trong runable nodes
                    if len(state[3]) > 0:
                        action = state[3][0]
                    else:
                        return None, None, None, None
                action_tensor = torch.tensor(action, dtype=torch.long).to(self.device)
                q_tensor = torch.tensor(q_value, dtype=torch.float32).to(self.device) if q_value is not None else torch.tensor(0.0).to(self.device)
                return action_tensor, None, None, q_tensor
        
        dqn_wrapper = DQNWrapper(q_network)
        train_makespan = greedy_average_makespan(dqn_wrapper, dataloader_train)
        val_makespan = greedy_average_makespan(dqn_wrapper, dataloader_val)
        
        writer.add_scalar("losses/train_average_makespan", train_makespan, update)
        writer.add_scalar("losses/val_average_makespan", val_makespan, update)
    
    print("SPS:", int(global_step / (time.time() - start_time)))
    writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

writer.close()

