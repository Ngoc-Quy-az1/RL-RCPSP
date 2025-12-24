# Test DQN model đơn giản
from model.dqn_agent import DQNAgent
from rcpsp_simulator.normal_env import Normal_environment
from DataLoader import Dataloader
from dataset_info import test_set_30
import torch
import numpy as np

print("Test DQN Agent...")

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Sử dụng device: {device}")

# Tạo DQN agent
dqn_agent = DQNAgent(
    num_layers=3,
    learn_eps=False,
    num_mlp_layers_feature_extract=2,
    num_mlp_layers_q=2,
    hidden_dim_q=32,
    input_dim=7,
    hidden_dim=64,
    neighbor_pooling_type='sum',
    device=device
).to(device)

print("✓ DQN Agent đã được tạo")

# Test với một instance
dataloader = Dataloader(test_set_30)
adj, fea, res, var = dataloader.read_instance(0)

env = Normal_environment()
state = env.reset(adj, fea, res, var)

print(f"✓ Environment đã được reset")
print(f"  - Số nodes: {len(state[1])}")
print(f"  - Runable nodes: {state[3]}")

# Test get_action
action, q_value = dqn_agent.get_action(state, epsilon=0.0, greedy_test=True)
print(f"✓ Action được chọn: {action}, Q-value: {q_value:.4f}")

# Test forward
if len(state[3]) > 0:
    q_values = dqn_agent.forward(state, state[3])
    print(f"✓ Q-values cho {len(state[3])} runable nodes:")
    for i, node_idx in enumerate(state[3][:5]):  # Chỉ in 5 đầu tiên
        print(f"    Node {node_idx}: Q-value = {q_values[i].item():.4f}")

print("\n✓ Tất cả test đã pass!")

