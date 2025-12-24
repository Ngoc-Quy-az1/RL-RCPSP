from Priority_rules.LFT_and_correspond_agent import LFT_agent, LST_agent
from Priority_rules.SPT_agent import SPT_agent
from Priority_rules.GRPW_agent import GRPW_agent
from Priority_rules.MTS_agent import MTS_agent

from DataLoader import Dataloader
from dataset_info import *
from rcpsp_simulator.normal_env import Normal_environment
from rcpsp_simulator.normal_res_env import Normal_res_environment
from model.actor_critic import Agent
import torch
import time
import copy
import numpy as np


def test_priority_rule(agent, dataloader, env_type='normal'):
    """
    Test một priority rule và trả về thống kê chi tiết
    """
    if env_type == 'normal':
        use_env = Normal_environment()
    else:
        use_env = Normal_res_environment()
    
    dataloader_copy = copy.deepcopy(dataloader)
    n_instances = dataloader_copy.num_instances
    makespan_list = []
    time_list = []
    
    start_time = time.time()
    for i in range(n_instances):
        adj, fea, res, var = dataloader_copy.next_instance()
        env = copy.deepcopy(use_env)
        state = env.reset(adj, fea, res, var)
        
        instance_start = time.time()
        while 1:
            jobdag = env.executor.jobdag
            action = agent(jobdag, state)
            state, _, done = env.step(action)
            if done == 1:
                makespan_list.append(env.executor.walltime)
                time_list.append(time.time() - instance_start)
                break
    
    total_time = time.time() - start_time
    
    if makespan_list:
        stats = {
            'mean': np.mean(makespan_list),
            'std': np.std(makespan_list),
            'min': np.min(makespan_list),
            'max': np.max(makespan_list),
            'median': np.median(makespan_list),
            'avg_time': np.mean(time_list),
            'total_time': total_time
        }
        return makespan_list, stats
    return None, None


def compare_priority_rules(agent_list, test_instance, env_type='normal', instance_name=''):
    """
    So sánh các priority rules và hiển thị kết quả trực quan
    """
    print("\n" + "=" * 100)
    print(" " * 30 + f"SO SÁNH PRIORITY RULES - {instance_name.upper()}")
    print("=" * 100)
    
    dataloader = Dataloader(test_instance)
    print(f"Dataset: {dataloader.num_instances} instances")
    print("=" * 100)
    
    results = {}
    
    # Test từng agent
    for agent in agent_list:
        makespans, stats = test_priority_rule(agent, dataloader, env_type)
        if stats:
            results[agent.__name__] = {'makespans': makespans, 'stats': stats}
    
    if not results:
        print("Không có kết quả để so sánh")
        return
    
    # Hiển thị bảng so sánh
    print(f"\n{'Algorithm':<20} {'Mean':<12} {'Min':<12} {'Max':<12} {'Median':<12} {'Std':<12} {'Time(s)':<12}")
    print("-" * 100)
    
    for agent_name, data in results.items():
        s = data['stats']
        print(f"{agent_name:<20} {s['mean']:<12.2f} {s['min']:<12.2f} {s['max']:<12.2f} "
              f"{s['median']:<12.2f} {s['std']:<12.2f} {s['avg_time']:<12.4f}")
    
    # Tìm algorithm tốt nhất
    best_agent = min(results.items(), key=lambda x: x[1]['stats']['mean'])
    print("\n" + "-" * 100)
    print(f"✓ Algorithm tốt nhất: {best_agent[0]}")
    print(f"  Makespan trung bình: {best_agent[1]['stats']['mean']:.2f}")
    print("=" * 100)
    
    return results


# Test configuration
agent_list = [SPT_agent, LFT_agent, LST_agent, GRPW_agent, MTS_agent]
if_variant = False

# RCPSP dataset
test_instances = [test_set_30, test_set_60, test_set_90, test_set_120, test_set_mix]
instance_names = ['set_30', 'set_60', 'set_90', 'set_120', 'set_mix']

# SRRCPSP dataset
var_test_instances = [test_set_U1_30, test_set_U1_60, test_set_U1_90, test_set_U1_120, test_set_U1_mix,
                      test_set_B1_30, test_set_B1_60, test_set_B1_90, test_set_B1_120, test_set_B1_mix,
                      test_set_Exp_30, test_set_Exp_60, test_set_Exp_90, test_set_Exp_120, test_set_Exp_mix]

if if_variant != True:
    all_instances = test_instances
    all_names = instance_names
    env_type = 'normal'
else:
    all_instances = var_test_instances
    all_names = [f"var_{i}" for i in range(len(var_test_instances))]
    env_type = 'variant'

# So sánh từng dataset
for test_instance, name in zip(all_instances, all_names):
    compare_priority_rules(agent_list, test_instance, env_type, name)




    # # env = Normal_environment()
    # env = Normal_res_environment()
    # SPT_makespan_list = []
    # start_time = time.time()
    # for i in range(n_instances):
    #     adj, fea, res, var = dataloader.next_instance()
    #     state = env.reset(adj, fea, res, var)
    #     while 1:
    #         jobdag = env.executor.jobdag
    #         action = SPT_agent(jobdag, state)
    #
    #         state, _, done = env.step(action)
    #         if done == 1:
    #             SPT_makespan_list.append(env.executor.walltime)
    #             break
    #
    # print('SPT average makespan:', sum(SPT_makespan_list) / len(SPT_makespan_list))
    # print('average time:', (time.time()-start_time)/n_instances)
    #
    #
    # # env = Normal_environment()
    # env = Normal_res_environment()
    # SPT_makespan_list = []
    # start_time = time.time()
    # for i in range(n_instances):
    #     adj, fea, res, var = dataloader.next_instance()
    #     state = env.reset(adj, fea, res, var)
    #     while 1:
    #         jobdag = env.executor.jobdag
    #         action = SPT_agent(jobdag, state)
    #
    #         state, _, done = env.step(action)
    #         if done == 1:
    #             SPT_makespan_list.append(env.executor.walltime)
    #             break
    #
    # print('SPT average makespan:', sum(SPT_makespan_list) / len(SPT_makespan_list))
    # print('average time:', (time.time()-start_time)/n_instances)
    #
    #
