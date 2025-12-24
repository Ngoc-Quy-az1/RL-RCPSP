import torch.nn as nn
from model.mlp import MLP
import torch.nn.functional as F
from model.graphcnn import GraphCNN
import torch
import numpy as np


class DQNAgent(nn.Module):

    def __init__(self,
                 # feature extraction net unique attributes:
                 num_layers,
                 learn_eps,
                 neighbor_pooling_type,
                 input_dim,
                 hidden_dim,
                 # feature extraction net MLP attributes:
                 num_mlp_layers_feature_extract,
                 # Q-network MLP attributes:
                 num_mlp_layers_q,
                 hidden_dim_q,
                 # shared attribute
                 device
                 ):
        super(DQNAgent, self).__init__()

        self.device = device
        self.feature_extract = GraphCNN(num_layers=num_layers,
                                        num_mlp_layers=num_mlp_layers_feature_extract,
                                        input_dim=input_dim,
                                        hidden_dim=hidden_dim,
                                        learn_eps=learn_eps,
                                        neighbor_pooling_type=neighbor_pooling_type,
                                        device=device).to(device)
        
        # Q-network: input là (node_features, graph_pooled, resource) -> Q-value
        # hidden_dim*2 + 4: node_features (hidden_dim) + graph_pooled (hidden_dim) + resource (4)
        self.q_network = MLP(num_mlp_layers_q, hidden_dim*2 + 4, hidden_dim_q, 1).to(device)

    def forward(self, state, runable_nodes_idx):

        adj = torch.FloatTensor(state[0]).to(self.device)
        x = torch.FloatTensor(state[1]).to(self.device) / 10
        resource = torch.FloatTensor(state[2]).to(self.device) / 10
        runable_nodes_idx_tensor = torch.LongTensor(runable_nodes_idx).to(self.device)
        num_nodes = adj.shape[0]

        graph_pool = torch.full(size=[1, num_nodes], fill_value=1 / num_nodes, 
                               dtype=torch.float32, device=self.device)

        h_pooled, h_nodes = self.feature_extract(x=x, adj=adj, graph_pool=graph_pool)

        # Lấy features của các runable nodes
        runable_nodes_features = torch.index_select(h_nodes, 0, runable_nodes_idx_tensor)
        
        # Repeat graph pooled và resource để concat với từng node
        h_pooled_repeated = h_pooled.expand_as(runable_nodes_features)
        resource_repeated = resource.repeat(runable_nodes_idx_tensor.shape[0], 1)

        # Concat features: [node_feature, graph_pooled, resource]
        concateFea = torch.cat((runable_nodes_features, h_pooled_repeated, resource_repeated), dim=-1)

        # Tính Q-values
        q_values = self.q_network(concateFea)
        # Đảm bảo trả về tensor 1D (không squeeze nếu chỉ có 1 node)
        q_values = q_values.squeeze()
        if q_values.dim() == 0:
            q_values = q_values.unsqueeze(0)
        return q_values

    def get_action(self, state, epsilon=0.0, greedy_test=False):

        runable_nodes_idx = state[3]
        
        if len(runable_nodes_idx) == 0:
            return None, None

        with torch.no_grad():
            q_values = self.forward(state, runable_nodes_idx)

        # Xử lý trường hợp q_values là scalar (khi chỉ có 1 node)
        if q_values.dim() == 0:
            q_values = q_values.unsqueeze(0)

        if greedy_test or np.random.random() > epsilon:
            # Greedy action
            action_idx = torch.argmax(q_values).item()
            action = int(runable_nodes_idx[action_idx])
            q_value = float(q_values[action_idx].item())
        else:
            # Random action
            action_idx = np.random.randint(len(runable_nodes_idx))
            action = int(runable_nodes_idx[action_idx])
            q_value = float(q_values[action_idx].item())

        return action, q_value

    def get_q_value(self, state, action, runable_nodes_idx):

        with torch.no_grad():
            q_values = self.forward(state, runable_nodes_idx)
            # Xử lý trường hợp q_values là scalar
            if q_values.dim() == 0:
                q_values = q_values.unsqueeze(0)
            action_idx = runable_nodes_idx.index(action)
            return q_values[action_idx]

