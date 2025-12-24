# So sánh kết quả giữa PPO và DQN cho bài toán RCPSP
from test_funcs.compute_greedy_makespan import greedy_average_makespan
from test_funcs.sample_average_makespan import sample_average_makespan
from dataset_info import *
from DataLoader import Dataloader
from model.actor_critic import Agent
from model.dqn_agent import DQNAgent
from rcpsp_simulator.skip_env import Skip_environment
from rcpsp_simulator.normal_env import Normal_environment
import torch
import numpy as np
import time
import copy
import matplotlib.pyplot as plt
import os
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon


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


def test_model_detailed(model_path, model_type, dataloader, n_samples=30, normal_env=False):
    """
    Test model và trả về thống kê chi tiết cho từng instance
    Returns: (makespan_list, stats_dict)
    """
    print(f"\nĐang test {model_type.upper()} model: {model_path}")
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    try:
        # PyTorch 2.6+ yêu cầu weights_only=False cho custom classes
        model = torch.load(model_path, map_location=device, weights_only=False)
        model.eval()
        
        if model_type == 'ppo':
            agent = model
        elif model_type == 'dqn':
            agent = DQNWrapper(model)
        else:
            raise ValueError(f"Model type không hợp lệ: {model_type}")
        
        dataloader_for_test = copy.deepcopy(dataloader)
        dataloader_for_test.repeat_times = 1
        
        if normal_env:
            env = Normal_environment()
        else:
            env = Skip_environment()
        
        makespan_list = []
        time_list = []
        
        for instance_idx in range(dataloader.num_instances):
            sample_results = []
            start_time = time.time()
            
            for n_sample in range(n_samples):
                adj, fea, res, var = dataloader.read_instance(instance_idx)
                state = env.reset(adj, fea, res, var)
                
                for step in range(100000):
                    action, _, _, _ = agent.get_action_and_value(state, greedy_test=(n_samples == 1))
                    if action is None:
                        break
                    state, reward, done = env.step(action.cpu().numpy() if hasattr(action, 'cpu') else action)
                    if done == 1:
                        sample_results.append(int(env.executor.walltime))
                        break
            
            if sample_results:
                best_makespan = min(sample_results)
                makespan_list.append(best_makespan)
                time_list.append((time.time() - start_time) / n_samples)
        
        if makespan_list:
            stats = {
                'mean': np.mean(makespan_list),
                'std': np.std(makespan_list),
                'min': np.min(makespan_list),
                'max': np.max(makespan_list),
                'median': np.median(makespan_list),
                'avg_time': np.mean(time_list) if time_list else 0
            }
            return makespan_list, stats
        else:
            return None, None
    
    except Exception as e:
        print(f"Lỗi khi load model: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def compare_models(ppo_model_path, dqn_model_path, dataloader, n_samples=30, normal_env=False, dataset_name=''):
    """
    So sánh kết quả giữa PPO và DQN cho bài toán RCPSP
    Hiển thị thống kê chi tiết và trực quan
    """
    print("=" * 100)
    print(" " * 30 + "SO SÁNH PPO VÀ DQN - BÀI TOÁN RCPSP")
    print("=" * 100)
    print(f"Dataset: {dataset_name} ({dataloader.num_instances} instances) | Samples: {n_samples} | Environment: {'Normal' if normal_env else 'Skip'}")
    print("=" * 100)
    
    # Test PPO
    ppo_makespans, ppo_stats = test_model_detailed(ppo_model_path, 'ppo', dataloader, n_samples, normal_env)
    
    # Test DQN
    dqn_makespans, dqn_stats = test_model_detailed(dqn_model_path, 'dqn', dataloader, n_samples, normal_env)
    
    if ppo_stats is None or dqn_stats is None:
        print("\n✗ Không thể so sánh do lỗi khi test models")
        return None, None
    
    # Tính số instances mà mỗi thuật toán tốt hơn
    ppo_better = 0
    dqn_better = 0
    equal = 0
    
    if ppo_makespans and dqn_makespans and len(ppo_makespans) == len(dqn_makespans):
        for ppo_ms, dqn_ms in zip(ppo_makespans, dqn_makespans):
            if ppo_ms < dqn_ms:
                ppo_better += 1
            elif dqn_ms < ppo_ms:
                dqn_better += 1
            else:
                equal += 1
    
    # In kết quả chi tiết
    print("\n" + "=" * 100)
    print(" " * 35 + "THỐNG KÊ MAKESPAN")
    print("=" * 100)
    print(f"{'Metric':<25} {'PPO':<25} {'DQN':<25} {'Chênh lệch':<20}")
    print("-" * 100)
    
    # Makespan trung bình
    mean_diff = ppo_stats['mean'] - dqn_stats['mean']
    mean_pct = (mean_diff / ppo_stats['mean']) * 100 if ppo_stats['mean'] > 0 else 0
    print(f"{'Makespan trung bình':<25} {ppo_stats['mean']:<25.2f} {dqn_stats['mean']:<25.2f} {mean_diff:+.2f} ({mean_pct:+.2f}%)")
    
    # Makespan tốt nhất
    min_diff = ppo_stats['min'] - dqn_stats['min']
    print(f"{'Makespan tốt nhất':<25} {ppo_stats['min']:<25.2f} {dqn_stats['min']:<25.2f} {min_diff:+.2f}")
    
    # Makespan tệ nhất
    max_diff = ppo_stats['max'] - dqn_stats['max']
    print(f"{'Makespan tệ nhất':<25} {ppo_stats['max']:<25.2f} {dqn_stats['max']:<25.2f} {max_diff:+.2f}")
    
    # Makespan trung vị
    median_diff = ppo_stats['median'] - dqn_stats['median']
    print(f"{'Makespan trung vị':<25} {ppo_stats['median']:<25.2f} {dqn_stats['median']:<25.2f} {median_diff:+.2f}")
    
    # Độ lệch chuẩn
    std_diff = ppo_stats['std'] - dqn_stats['std']
    print(f"{'Độ lệch chuẩn (Std)':<25} {ppo_stats['std']:<25.2f} {dqn_stats['std']:<25.2f} {std_diff:+.2f}")
    
    # Thời gian inference
    time_diff = ppo_stats['avg_time'] - dqn_stats['avg_time']
    print(f"{'Thời gian/instance (s)':<25} {ppo_stats['avg_time']:<25.4f} {dqn_stats['avg_time']:<25.4f} {time_diff:+.4f}")
    
    print("-" * 100)
    
    # So sánh số instances
    if ppo_makespans and dqn_makespans:
        print(f"\n{'Số instances tốt hơn':<25} {ppo_better:<25} {dqn_better:<25} {'Equal: ' + str(equal):<20}")
        ppo_win_rate = (ppo_better / len(ppo_makespans)) * 100 if ppo_makespans else 0
        dqn_win_rate = (dqn_better / len(dqn_makespans)) * 100 if dqn_makespans else 0
        print(f"{'Tỷ lệ thắng (%)':<25} {ppo_win_rate:<25.1f} {dqn_win_rate:<25.1f}")
    
    # Kết luận
    print("\n" + "=" * 100)
    print(" " * 35 + "KẾT LUẬN")
    print("=" * 100)
    
    if ppo_stats['mean'] < dqn_stats['mean']:
        improvement = ((dqn_stats['mean'] - ppo_stats['mean']) / dqn_stats['mean']) * 100
        print(f"✓ PPO TỐT HƠN DQN")
        print(f"  - Makespan trung bình thấp hơn: {dqn_stats['mean'] - ppo_stats['mean']:.2f} đơn vị ({improvement:.2f}%)")
        print(f"  - Thắng {ppo_better}/{len(ppo_makespans) if ppo_makespans else 0} instances ({ppo_win_rate:.1f}%)")
    elif dqn_stats['mean'] < ppo_stats['mean']:
        improvement = ((ppo_stats['mean'] - dqn_stats['mean']) / ppo_stats['mean']) * 100
        print(f"✓ DQN TỐT HƠN PPO")
        print(f"  - Makespan trung bình thấp hơn: {ppo_stats['mean'] - dqn_stats['mean']:.2f} đơn vị ({improvement:.2f}%)")
        print(f"  - Thắng {dqn_better}/{len(dqn_makespans) if dqn_makespans else 0} instances ({dqn_win_rate:.1f}%)")
    else:
        print("✓ HAI THUẬT TOÁN CÓ KẾT QUẢ TƯƠNG ĐƯƠNG")
    
    # Độ ổn định
    if ppo_stats['std'] < dqn_stats['std']:
        print(f"  - PPO ổn định hơn (std: {ppo_stats['std']:.2f} vs {dqn_stats['std']:.2f})")
    elif dqn_stats['std'] < ppo_stats['std']:
        print(f"  - DQN ổn định hơn (std: {dqn_stats['std']:.2f} vs {ppo_stats['std']:.2f})")
    
    print("=" * 100)
    
    # Phân tích thống kê chi tiết
    statistical_analysis_ppo_dqn(ppo_makespans, dqn_makespans, dataset_name)
    
    # Tạo biểu đồ so sánh
    create_comparison_plots(ppo_makespans, dqn_makespans, ppo_stats, dqn_stats, dataset_name)
    
    return ppo_stats['mean'], dqn_stats['mean']


def cohens_d(group1, group2):
    """Tính Cohen's d - effect size"""
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def interpret_effect_size(d):
    """Giải thích effect size"""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "rất nhỏ"
    elif abs_d < 0.5:
        return "nhỏ"
    elif abs_d < 0.8:
        return "trung bình"
    else:
        return "lớn"


def statistical_analysis_ppo_dqn(ppo_makespans, dqn_makespans, dataset_name=''):
    """
    Phân tích thống kê chi tiết để kiểm tra sự khác biệt có ý nghĩa giữa PPO và DQN
    """
    if ppo_makespans is None or dqn_makespans is None:
        return
    
    ppo_data = np.array(ppo_makespans)
    dqn_data = np.array(dqn_makespans)
    
    print("\n" + "=" * 100)
    print(" " * 30 + "PHÂN TÍCH THỐNG KÊ CHI TIẾT - PPO vs DQN")
    print("=" * 100)
    
    # 1. Paired t-test
    print("\n1. KIỂM ĐỊNH T-TEST (Paired t-test)")
    print("-" * 100)
    t_stat, p_value_ttest = ttest_rel(ppo_data, dqn_data)
    print(f"T-statistic: {t_stat:.4f}")
    print(f"p-value: {p_value_ttest:.6f}")
    if p_value_ttest < 0.05:
        print("✓ CÓ sự khác biệt có ý nghĩa thống kê (p < 0.05)")
    else:
        print("✗ KHÔNG có sự khác biệt có ý nghĩa thống kê (p >= 0.05)")
    print()
    
    # 2. Wilcoxon signed-rank test (non-parametric)
    print("2. KIỂM ĐỊNH WILCOXON (Wilcoxon signed-rank test - Non-parametric)")
    print("-" * 100)
    try:
        w_stat, p_value_wilcoxon = wilcoxon(ppo_data, dqn_data, alternative='two-sided')
        print(f"W-statistic: {w_stat:.4f}")
        print(f"p-value: {p_value_wilcoxon:.6f}")
        if p_value_wilcoxon < 0.05:
            print("✓ CÓ sự khác biệt có ý nghĩa thống kê (p < 0.05)")
        else:
            print("✗ KHÔNG có sự khác biệt có ý nghĩa thống kê (p >= 0.05)")
    except Exception as e:
        print(f"Không thể thực hiện Wilcoxon test: {e}")
        p_value_wilcoxon = p_value_ttest
    print()
    
    # 3. Effect size (Cohen's d)
    print("3. EFFECT SIZE (Cohen's d)")
    print("-" * 100)
    d = cohens_d(ppo_data, dqn_data)
    effect_str = interpret_effect_size(d)
    print(f"Cohen's d: {d:.4f} ({effect_str})")
    print("\nGiải thích effect size:")
    print("  |d| < 0.2: rất nhỏ (không đáng kể)")
    print("  0.2 ≤ |d| < 0.5: nhỏ")
    print("  0.5 ≤ |d| < 0.8: trung bình")
    print("  |d| ≥ 0.8: lớn (rất đáng kể)")
    print()
    
    # 4. Confidence Intervals
    print("4. KHOẢNG TIN CẬY 95% CHO MAKESPAN TRUNG BÌNH")
    print("-" * 100)
    print(f"{'Algorithm':<25} {'Mean':<15} {'CI Lower':<15} {'CI Upper':<15} {'CI Width':<15}")
    print("-" * 100)
    
    for name, data in [('PPO', ppo_data), ('DQN', dqn_data)]:
        mean = np.mean(data)
        std = np.std(data, ddof=1)
        n = len(data)
        se = std / np.sqrt(n)
        t_critical = stats.t.ppf(0.975, df=n-1)
        ci_lower = mean - t_critical * se
        ci_upper = mean + t_critical * se
        ci_width = ci_upper - ci_lower
        print(f"{name:<25} {mean:>14.2f} {ci_lower:>14.2f} {ci_upper:>14.2f} {ci_width:>14.2f}")
    
    # CI cho sự khác biệt
    diff_data = ppo_data - dqn_data
    diff_mean = np.mean(diff_data)
    diff_std = np.std(diff_data, ddof=1)
    diff_se = diff_std / np.sqrt(len(diff_data))
    diff_ci_lower = diff_mean - t_critical * diff_se
    diff_ci_upper = diff_mean + t_critical * diff_se
    print("-" * 100)
    print(f"{'Difference (PPO-DQN)':<25} {diff_mean:>14.2f} {diff_ci_lower:>14.2f} {diff_ci_upper:>14.2f} {diff_ci_upper-diff_ci_lower:>14.2f}")
    print()
    
    # 5. Tóm tắt
    print("5. TÓM TẮT PHÂN TÍCH")
    print("-" * 100)
    p_value_final = min(p_value_ttest, p_value_wilcoxon)
    
    if p_value_final < 0.05:
        if diff_mean < 0:
            print("✓ PPO TỐT HƠN DQN một cách có ý nghĩa thống kê")
            print(f"  - Chênh lệch trung bình: {abs(diff_mean):.2f} đơn vị (PPO thấp hơn)")
        else:
            print("✓ DQN TỐT HƠN PPO một cách có ý nghĩa thống kê")
            print(f"  - Chênh lệch trung bình: {abs(diff_mean):.2f} đơn vị (DQN thấp hơn)")
    else:
        print("✗ KHÔNG có sự khác biệt có ý nghĩa thống kê giữa PPO và DQN")
        print(f"  - Chênh lệch trung bình: {diff_mean:.2f} đơn vị (không đáng kể)")
    
    print(f"  - p-value: {p_value_final:.6f}")
    print(f"  - Effect size (Cohen's d): {d:.4f} ({effect_str})")
    
    if abs(d) >= 0.8:
        print("  - ⚠ Sự khác biệt có độ lớn LỚN (rất đáng kể)")
    elif abs(d) >= 0.5:
        print("  - ⚠ Sự khác biệt có độ lớn TRUNG BÌNH")
    elif abs(d) >= 0.2:
        print("  - Sự khác biệt có độ lớn NHỎ")
    else:
        print("  - Sự khác biệt có độ lớn RẤT NHỎ (không đáng kể)")
    
    print("=" * 100)


def create_comparison_plots(ppo_makespans, dqn_makespans, ppo_stats, dqn_stats, dataset_name=''):
    """
    Tạo các biểu đồ trực quan so sánh PPO và DQN
    """
    if ppo_makespans is None or dqn_makespans is None:
        return
    
    # Tạo thư mục để lưu biểu đồ
    os.makedirs('comparison_plots', exist_ok=True)
    
    # 1. Bar chart so sánh các metrics chính
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'So sánh PPO và DQN - Dataset: {dataset_name}', fontsize=16, fontweight='bold')
    
    # 1.1 Makespan trung bình, min, max, median
    ax1 = axes[0, 0]
    metrics = ['Mean', 'Min', 'Max', 'Median']
    ppo_values = [ppo_stats['mean'], ppo_stats['min'], ppo_stats['max'], ppo_stats['median']]
    dqn_values = [dqn_stats['mean'], dqn_stats['min'], dqn_stats['max'], dqn_stats['median']]
    
    x = np.arange(len(metrics))
    width = 0.35
    ax1.bar(x - width/2, ppo_values, width, label='PPO', color='#2E86AB', alpha=0.8)
    ax1.bar(x + width/2, dqn_values, width, label='DQN', color='#A23B72', alpha=0.8)
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Makespan')
    ax1.set_title('So sánh Makespan Metrics')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 1.2 Độ lệch chuẩn và thời gian
    ax2 = axes[0, 1]
    metrics2 = ['Std', 'Time (s)']
    ppo_values2 = [ppo_stats['std'], ppo_stats['avg_time']]
    dqn_values2 = [dqn_stats['std'], dqn_stats['avg_time']]
    
    x2 = np.arange(len(metrics2))
    ax2.bar(x2 - width/2, ppo_values2, width, label='PPO', color='#2E86AB', alpha=0.8)
    ax2.bar(x2 + width/2, dqn_values2, width, label='DQN', color='#A23B72', alpha=0.8)
    ax2.set_xlabel('Metrics')
    ax2.set_ylabel('Giá trị')
    ax2.set_title('Độ ổn định và Thời gian')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics2)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 1.3 Box plot phân phối makespan
    ax3 = axes[1, 0]
    data_to_plot = [ppo_makespans, dqn_makespans]
    bp = ax3.boxplot(data_to_plot, labels=['PPO', 'DQN'], patch_artist=True)
    bp['boxes'][0].set_facecolor('#2E86AB')
    bp['boxes'][1].set_facecolor('#A23B72')
    ax3.set_ylabel('Makespan')
    ax3.set_title('Phân phối Makespan (Box Plot)')
    ax3.grid(True, alpha=0.3)
    
    # 1.4 Histogram so sánh phân phối
    ax4 = axes[1, 1]
    ax4.hist(ppo_makespans, bins=20, alpha=0.6, label='PPO', color='#2E86AB', edgecolor='black')
    ax4.hist(dqn_makespans, bins=20, alpha=0.6, label='DQN', color='#A23B72', edgecolor='black')
    ax4.set_xlabel('Makespan')
    ax4.set_ylabel('Số lượng instances')
    ax4.set_title('Phân phối Makespan (Histogram)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = f'comparison_plots/comparison_{dataset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ: {plot_path}")
    plt.close()
    
    # 2. Biểu đồ so sánh từng instance
    fig2, ax = plt.subplots(figsize=(14, 6))
    instance_indices = np.arange(len(ppo_makespans))
    ax.plot(instance_indices, ppo_makespans, 'o-', label='PPO', color='#2E86AB', alpha=0.7, markersize=4)
    ax.plot(instance_indices, dqn_makespans, 's-', label='DQN', color='#A23B72', alpha=0.7, markersize=4)
    ax.set_xlabel('Instance Index')
    ax.set_ylabel('Makespan')
    ax.set_title(f'So sánh Makespan từng Instance - {dataset_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path2 = f'comparison_plots/instance_comparison_{dataset_name}.png'
    plt.savefig(plot_path2, dpi=300, bbox_inches='tight')
    print(f"✓ Đã lưu biểu đồ: {plot_path2}")
    plt.close()
    
    # 3. Biểu đồ chênh lệch
    fig3, ax = plt.subplots(figsize=(12, 6))
    differences = np.array(ppo_makespans) - np.array(dqn_makespans)
    colors = ['green' if d < 0 else 'red' for d in differences]
    ax.bar(instance_indices, differences, color=colors, alpha=0.6, edgecolor='black')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel('Instance Index')
    ax.set_ylabel('Chênh lệch Makespan (PPO - DQN)')
    ax.set_title(f'Chênh lệch Makespan giữa PPO và DQN - {dataset_name}\n(Xanh: PPO tốt hơn, Đỏ: DQN tốt hơn)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path3 = f'comparison_plots/difference_{dataset_name}.png'
    plt.savefig(plot_path3, dpi=300, bbox_inches='tight')
    print(f"✓ Đã lưu biểu đồ: {plot_path3}")
    plt.close()
    
    # 4. Biểu đồ Confidence Intervals
    fig4, ax = plt.subplots(figsize=(10, 6))
    ppo_mean = ppo_stats['mean']
    dqn_mean = dqn_stats['mean']
    
    # Tính CI
    ppo_data = np.array(ppo_makespans)
    dqn_data = np.array(dqn_makespans)
    
    ppo_std = np.std(ppo_data, ddof=1)
    dqn_std = np.std(dqn_data, ddof=1)
    n = len(ppo_data)
    t_critical = stats.t.ppf(0.975, df=n-1)
    
    ppo_se = ppo_std / np.sqrt(n)
    dqn_se = dqn_std / np.sqrt(n)
    
    ppo_ci_lower = ppo_mean - t_critical * ppo_se
    ppo_ci_upper = ppo_mean + t_critical * ppo_se
    dqn_ci_lower = dqn_mean - t_critical * dqn_se
    dqn_ci_upper = dqn_mean + t_critical * dqn_se
    
    x_pos = np.arange(2)
    means = [ppo_mean, dqn_mean]
    errors = [[ppo_mean - ppo_ci_lower, dqn_mean - dqn_ci_lower],
              [ppo_ci_upper - ppo_mean, dqn_ci_upper - dqn_mean]]
    
    bars = ax.barh(x_pos, means, xerr=errors, capsize=10, alpha=0.7, 
                   color=['#2E86AB', '#A23B72'], edgecolor='black', linewidth=1.5)
    ax.set_yticks(x_pos)
    ax.set_yticklabels(['PPO', 'DQN'])
    ax.set_xlabel('Makespan (với 95% Confidence Interval)')
    ax.set_title(f'Khoảng tin cậy 95% cho Makespan trung bình - {dataset_name}')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Thêm giá trị
    for i, (bar, mean, ci_l, ci_u) in enumerate(zip(bars, means, 
                                                       [ppo_ci_lower, dqn_ci_lower], 
                                                       [ppo_ci_upper, dqn_ci_upper])):
        ax.text(mean, i, f' {mean:.2f}', va='center', fontweight='bold', fontsize=11)
        ax.text(ci_l, i, f'[{ci_l:.1f}', va='center', ha='right', fontsize=9, alpha=0.7)
        ax.text(ci_u, i, f'{ci_u:.1f}]', va='center', ha='left', fontsize=9, alpha=0.7)
    
    plt.tight_layout()
    plot_path4 = f'comparison_plots/confidence_intervals_{dataset_name}.png'
    plt.savefig(plot_path4, dpi=300, bbox_inches='tight')
    print(f"✓ Đã lưu biểu đồ: {plot_path4}")
    plt.close()
    
    # 5. Biểu đồ scatter plot so sánh
    fig5, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(ppo_makespans, dqn_makespans, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    
    # Đường y=x (nếu bằng nhau)
    min_val = min(min(ppo_makespans), min(dqn_makespans))
    max_val = max(max(ppo_makespans), max(dqn_makespans))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='y=x (bằng nhau)')
    
    ax.set_xlabel('PPO Makespan')
    ax.set_ylabel('DQN Makespan')
    ax.set_title(f'Scatter Plot: PPO vs DQN - {dataset_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path5 = f'comparison_plots/scatter_{dataset_name}.png'
    plt.savefig(plot_path5, dpi=300, bbox_inches='tight')
    print(f"✓ Đã lưu biểu đồ: {plot_path5}")
    plt.close()


def create_summary_plot(all_results):
    """Tạo biểu đồ tổng hợp kết quả trên tất cả datasets"""
    if not all_results:
        return
    
    os.makedirs('comparison_plots', exist_ok=True)
    
    datasets = list(all_results.keys())
    ppo_means = [all_results[d]['ppo_mean'] for d in datasets]
    dqn_means = [all_results[d]['dqn_mean'] for d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Tổng hợp so sánh PPO và DQN trên tất cả datasets', fontsize=16, fontweight='bold')
    
    # 1. Bar chart so sánh mean
    ax1 = axes[0, 0]
    x = np.arange(len(datasets))
    width = 0.35
    ax1.bar(x - width/2, ppo_means, width, label='PPO', color='#2E86AB', alpha=0.8)
    ax1.bar(x + width/2, dqn_means, width, label='DQN', color='#A23B72', alpha=0.8)
    ax1.set_xlabel('Dataset')
    ax1.set_ylabel('Makespan trung bình')
    ax1.set_title('So sánh Makespan trung bình')
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Line chart
    ax2 = axes[0, 1]
    ax2.plot(datasets, ppo_means, 'o-', label='PPO', color='#2E86AB', linewidth=2, markersize=8)
    ax2.plot(datasets, dqn_means, 's-', label='DQN', color='#A23B72', linewidth=2, markersize=8)
    ax2.set_xlabel('Dataset')
    ax2.set_ylabel('Makespan trung bình')
    ax2.set_title('Xu hướng Makespan theo Dataset')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Chênh lệch
    ax3 = axes[1, 0]
    differences = [ppo - dqn for ppo, dqn in zip(ppo_means, dqn_means)]
    colors_diff = ['green' if d < 0 else 'red' for d in differences]
    ax3.bar(datasets, differences, color=colors_diff, alpha=0.7, edgecolor='black')
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax3.set_xlabel('Dataset')
    ax3.set_ylabel('Chênh lệch (PPO - DQN)')
    ax3.set_title('Chênh lệch Makespan (Xanh: PPO tốt hơn, Đỏ: DQN tốt hơn)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Win rate
    ax4 = axes[1, 1]
    ppo_wins = sum(1 for r in all_results.values() if r['ppo_better'])
    dqn_wins = len(all_results) - ppo_wins
    ax4.bar(['PPO', 'DQN'], [ppo_wins, dqn_wins], color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black')
    ax4.set_ylabel('Số datasets tốt hơn')
    ax4.set_title('Số lượng datasets mà mỗi algorithm tốt hơn')
    ax4.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate([ppo_wins, dqn_wins]):
        ax4.text(i, v, str(v), ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plot_path = 'comparison_plots/summary_all_datasets.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ tổng hợp: {plot_path}")
    plt.close()


if __name__ == "__main__":
    # Cấu hình test - chạy trên TẤT CẢ datasets
    datasets_config = [
        ('set_30', test_set_30, './test_models/set_30.pt'),
        ('set_60', test_set_60, './test_models/set_60.pt'),
        ('set_90', test_set_90, './test_models/set_90.pt'),
        ('set_120', test_set_120, './test_models/set_120.pt'),
    ]
    
    n_samples = 30
    normal_env = False
    
    # Tổng hợp kết quả
    all_results = {}
    
    print("\n" + "=" * 100)
    print(" " * 30 + "SO SÁNH PPO VÀ DQN - TẤT CẢ DATASETS")
    print("=" * 100)
    
    import glob
    
    for dataset_type, test_set, ppo_model_path in datasets_config:
        print(f"\n{'='*100}")
        print(f"Đang xử lý dataset: {dataset_type}")
        print(f"{'='*100}\n")
        
        # Tự động tìm DQN model mới nhất
        dqn_models = glob.glob(f'./saves/dqn_{dataset_type}*.pt')
        if dqn_models:
            dqn_model = max(dqn_models, key=os.path.getmtime)
            print(f"✓ Tìm thấy DQN model: {dqn_model}")
        else:
            print(f"✗ Cảnh báo: Không tìm thấy DQN model cho {dataset_type}")
            continue
        
        # Kiểm tra PPO model
        if not os.path.exists(ppo_model_path):
            print(f"✗ Cảnh báo: Không tìm thấy PPO model: {ppo_model_path}")
            continue
        
        # Load dataloader
        dataloader = Dataloader(test_set)
        
        # So sánh
        ppo_mean, dqn_mean = compare_models(
            ppo_model_path, dqn_model, dataloader, 
            n_samples, normal_env, dataset_type
        )
        
        if ppo_mean and dqn_mean:
            all_results[dataset_type] = {
                'ppo_mean': ppo_mean,
                'dqn_mean': dqn_mean,
                'ppo_better': ppo_mean < dqn_mean,
                'improvement': abs(ppo_mean - dqn_mean) / max(ppo_mean, dqn_mean) * 100
            }
    
    # Tổng hợp kết quả cuối cùng
    if all_results:
        print("\n" + "=" * 100)
        print(" " * 35 + "TỔNG HỢP KẾT QUẢ TẤT CẢ DATASETS")
        print("=" * 100)
        print(f"{'Dataset':<15} {'PPO Mean':<15} {'DQN Mean':<15} {'Tốt hơn':<15} {'Cải thiện (%)':<15}")
        print("-" * 100)
        
        ppo_wins = 0
        dqn_wins = 0
        
        for dataset, result in all_results.items():
            better = "PPO" if result['ppo_better'] else "DQN"
            if result['ppo_better']:
                ppo_wins += 1
            else:
                dqn_wins += 1
            
            print(f"{dataset:<15} {result['ppo_mean']:<15.2f} {result['dqn_mean']:<15.2f} "
                  f"{better:<15} {result['improvement']:<15.2f}")
        
        print("-" * 100)
        print(f"{'Tổng kết':<15} {'':<15} {'':<15} {'PPO: ' + str(ppo_wins):<15} {'DQN: ' + str(dqn_wins):<15}")
        print("=" * 100)
        
        # Tạo biểu đồ tổng hợp
        create_summary_plot(all_results)
    else:
        print("\n✗ Không có kết quả để tổng hợp")


def create_summary_plot(all_results):
    """Tạo biểu đồ tổng hợp kết quả trên tất cả datasets"""
    if not all_results:
        return
    
    os.makedirs('comparison_plots', exist_ok=True)
    
    datasets = list(all_results.keys())
    ppo_means = [all_results[d]['ppo_mean'] for d in datasets]
    dqn_means = [all_results[d]['dqn_mean'] for d in datasets]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Tổng hợp so sánh PPO và DQN trên tất cả datasets', fontsize=16, fontweight='bold')
    
    # 1. Bar chart so sánh mean
    ax1 = axes[0, 0]
    x = np.arange(len(datasets))
    width = 0.35
    ax1.bar(x - width/2, ppo_means, width, label='PPO', color='#2E86AB', alpha=0.8)
    ax1.bar(x + width/2, dqn_means, width, label='DQN', color='#A23B72', alpha=0.8)
    ax1.set_xlabel('Dataset')
    ax1.set_ylabel('Makespan trung bình')
    ax1.set_title('So sánh Makespan trung bình')
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Line chart
    ax2 = axes[0, 1]
    ax2.plot(datasets, ppo_means, 'o-', label='PPO', color='#2E86AB', linewidth=2, markersize=8)
    ax2.plot(datasets, dqn_means, 's-', label='DQN', color='#A23B72', linewidth=2, markersize=8)
    ax2.set_xlabel('Dataset')
    ax2.set_ylabel('Makespan trung bình')
    ax2.set_title('Xu hướng Makespan theo Dataset')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Chênh lệch
    ax3 = axes[1, 0]
    differences = [ppo - dqn for ppo, dqn in zip(ppo_means, dqn_means)]
    colors_diff = ['green' if d < 0 else 'red' for d in differences]
    ax3.bar(datasets, differences, color=colors_diff, alpha=0.7, edgecolor='black')
    ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax3.set_xlabel('Dataset')
    ax3.set_ylabel('Chênh lệch (PPO - DQN)')
    ax3.set_title('Chênh lệch Makespan (Xanh: PPO tốt hơn, Đỏ: DQN tốt hơn)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Win rate
    ax4 = axes[1, 1]
    ppo_wins = sum(1 for r in all_results.values() if r['ppo_better'])
    dqn_wins = len(all_results) - ppo_wins
    ax4.bar(['PPO', 'DQN'], [ppo_wins, dqn_wins], color=['#2E86AB', '#A23B72'], alpha=0.8, edgecolor='black')
    ax4.set_ylabel('Số datasets tốt hơn')
    ax4.set_title('Số lượng datasets mà mỗi algorithm tốt hơn')
    ax4.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate([ppo_wins, dqn_wins]):
        ax4.text(i, v, str(v), ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plot_path = 'comparison_plots/summary_all_datasets.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ tổng hợp: {plot_path}")
    plt.close()

