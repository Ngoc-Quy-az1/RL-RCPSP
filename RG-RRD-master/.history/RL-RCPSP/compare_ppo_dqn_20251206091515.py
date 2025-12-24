# So sánh kết quả giữa PPO và DQN
from test_funcs.compute_greedy_makespan import greedy_average_makespan
from test_funcs.sample_average_makespan import sample_average_makespan
from dataset_info import *
from DataLoader import Dataloader
from model.actor_critic import Agent
from model.dqn_agent import DQNAgent
import torch
import numpy as np
import time


# Wrapper để DQN có thể dùng với hàm test hiện có
class DQNWrapper:
    def __init__(self, dqn_agent):
        self.dqn_agent = dqn_agent
        self.device = dqn_agent.device
    
    def get_action_and_value(self, state, greedy_test=False):
        """Wrapper để tương thích với Agent interface"""
        action, q_value = self.dqn_agent.get_action(state, epsilon=0.0, greedy_test=True)
        if action is None:
            # Nếu không có action, trả về action đầu tiên trong runable nodes
            if len(state[3]) > 0:
                action = state[3][0]
            else:
                return None, None, None, None
        
        q_tensor = torch.tensor(q_value, dtype=torch.float32).to(self.device)
        action_tensor = torch.tensor(action, dtype=torch.long).to(self.device)
        return action_tensor, None, None, q_tensor


def test_model(model_path, model_type, dataloader, n_samples=30, normal_env=False):
    """
    Test một model và trả về kết quả
    Args:
        model_path: đường dẫn đến model
        model_type: 'ppo' hoặc 'dqn'
        dataloader: dataloader để test
        n_samples: số lần sample (cho sampling mode)
        normal_env: sử dụng normal environment hay skip environment
    Returns:
        average_makespan: makespan trung bình
        average_time: thời gian trung bình
    """
    print(f"\nĐang test {model_type.upper()} model: {model_path}")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    try:
        model = torch.load(model_path, map_location=device)
        model.eval()
        
        if model_type == 'ppo':
            agent = model
        elif model_type == 'dqn':
            agent = DQNWrapper(model)
        else:
            raise ValueError(f"Model type không hợp lệ: {model_type}")
        
        # Test với greedy policy
        if n_samples == 1:
            average_makespan = greedy_average_makespan(agent, dataloader, normal_env=normal_env)
            average_time = 0  # Không đo thời gian cho greedy
        else:
            # Tạo một wrapper để tương thích với sample_average_makespan
            # sample_average_makespan nhận model_path, nhưng ta đã load model rồi
            # Nên ta cần test trực tiếp
            from test_funcs.sample_average_makespan import sample_average_makespan
            from rcpsp_simulator.skip_env import Skip_environment
            from rcpsp_simulator.normal_env import Normal_environment
            import copy as cp
            
            dataloader_for_test = cp.deepcopy(dataloader)
            dataloader_for_test.repeat_times = 1
            
            if normal_env:
                env = Normal_environment()
            else:
                env = Skip_environment()
            
            all_data_store = []
            all_time_list = []
            for instance_idx in range(dataloader.num_instances):
                sample_result = []
                start_time = time.time()
                for n_sample in range(n_samples):
                    adj, fea, res, var = dataloader.read_instance(instance_idx)
                    state = env.reset(adj, fea, res, var)
                    
                    for step in range(100000):
                        action, _, _, _ = agent.get_action_and_value(state, greedy_test=False)
                        if action is None:
                            break
                        state, reward, done = env.step(action.cpu().numpy() if hasattr(action, 'cpu') else action)
                        if done == 1:
                            sample_result.append(int(env.executor.walltime))
                            all_time_list.append(time.time() - start_time)
                            break
                
                if sample_result:
                    all_data_store.append(min(sample_result))
            
            if all_data_store:
                average_makespan = sum(all_data_store) / len(all_data_store)
                average_time = sum(all_time_list) / len(all_time_list) if all_time_list else 0
            else:
                average_makespan = None
                average_time = None
        
        return average_makespan, average_time
    
    except Exception as e:
        print(f"Lỗi khi load model: {e}")
        return None, None


def compare_models(ppo_model_path, dqn_model_path, dataloader, n_samples=30, normal_env=False):
    """
    So sánh kết quả giữa PPO và DQN
    """
    print("=" * 80)
    print("SO SÁNH KẾT QUẢ PPO VÀ DQN")
    print("=" * 80)
    
    # Test PPO
    ppo_makespan, ppo_time = test_model(ppo_model_path, 'ppo', dataloader, n_samples, normal_env)
    
    # Test DQN
    dqn_makespan, dqn_time = test_model(dqn_model_path, 'dqn', dataloader, n_samples, normal_env)
    
    # In kết quả
    print("\n" + "=" * 80)
    print("KẾT QUẢ SO SÁNH")
    print("=" * 80)
    print(f"{'Metric':<30} {'PPO':<20} {'DQN':<20} {'Chênh lệch':<15}")
    print("-" * 80)
    
    if ppo_makespan is not None and dqn_makespan is not None:
        diff = ppo_makespan - dqn_makespan
        diff_pct = (diff / ppo_makespan) * 100 if ppo_makespan > 0 else 0
        print(f"{'Average Makespan':<30} {ppo_makespan:<20.2f} {dqn_makespan:<20.2f} {diff:+.2f} ({diff_pct:+.2f}%)")
        
        if ppo_time is not None and dqn_time is not None:
            print(f"{'Average Time (s)':<30} {ppo_time:<20.4f} {dqn_time:<20.4f} {ppo_time-dqn_time:+.4f}")
        
        # Xác định thuật toán tốt hơn
        print("\n" + "-" * 80)
        if ppo_makespan < dqn_makespan:
            print(f"✓ PPO tốt hơn DQN: {dqn_makespan - ppo_makespan:.2f} đơn vị ({((dqn_makespan - ppo_makespan) / dqn_makespan * 100):.2f}%)")
        elif dqn_makespan < ppo_makespan:
            print(f"✓ DQN tốt hơn PPO: {ppo_makespan - dqn_makespan:.2f} đơn vị ({((ppo_makespan - dqn_makespan) / ppo_makespan * 100):.2f}%)")
        else:
            print("✓ Hai thuật toán có kết quả tương đương")
    else:
        print("Không thể so sánh do lỗi khi test models")
    
    print("=" * 80)
    
    return ppo_makespan, dqn_makespan


if __name__ == "__main__":
    # Cấu hình test
    dataset_type = 'set_30'  # Có thể thay đổi: set_30, set_60, set_90, set_120, set_mix
    n_samples = 30
    normal_env = False
    
    # Đường dẫn models (cần thay đổi theo models thực tế)
    ppo_model = './test_models/set_30.pt'  # Hoặc đường dẫn đến PPO model đã train
    dqn_model = './saves/dqn_set_30_20_321.pt'  # Hoặc đường dẫn đến DQN model đã train
    
    # Load dataloader
    if dataset_type == 'set_30':
        dataloader = Dataloader(test_set_30)
    elif dataset_type == 'set_60':
        dataloader = Dataloader(test_set_60)
    elif dataset_type == 'set_90':
        dataloader = Dataloader(test_set_90)
    elif dataset_type == 'set_120':
        dataloader = Dataloader(test_set_120)
    elif dataset_type == 'set_mix':
        dataloader = Dataloader(test_set_mix)
    else:
        raise ValueError(f"Dataset type không hợp lệ: {dataset_type}")
    
    # So sánh
    compare_models(ppo_model, dqn_model, dataloader, n_samples, normal_env)

