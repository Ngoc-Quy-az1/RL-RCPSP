from Priority_rules.LFT_and_correspond_agent import LFT_agent, LST_agent
from Priority_rules.SPT_agent import SPT_agent
from Priority_rules.GRPW_agent import GRPW_agent
from Priority_rules.MTS_agent import MTS_agent

from DataLoader import Dataloader
from dataset_info import *
from rcpsp_simulator.normal_env import Normal_environment
from rcpsp_simulator.normal_res_env import Normal_res_environment
from rcpsp_simulator.skip_env import Skip_environment
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats
from scipy.stats import ttest_rel, wilcoxon, mannwhitneyu, f_oneway


def test_priority_rule(agent, dataloader, env_type='normal', use_skip_env=False):
    """
    Test một priority rule và trả về thống kê chi tiết
    """
    if use_skip_env:
        use_env = Skip_environment()
    elif env_type == 'normal':
        use_env = Normal_environment()
    else:
        use_env = Normal_res_environment()
    
    dataloader_copy = copy.deepcopy(dataloader)
    dataloader_copy.repeat_times = 1
    n_instances = dataloader_copy.num_instances
    makespan_list = []
    time_list = []
    
    start_time = time.time()
    for i in range(n_instances):
        adj, fea, res, var = dataloader_copy.read_instance(i)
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


def compare_priority_rules(agent_list, test_instance, env_type='normal', instance_name='', use_skip_env=False):
    """
    So sánh các priority rules và hiển thị kết quả trực quan
    """
    print("\n" + "=" * 100)
    print(" " * 30 + f"SO SÁNH PRIORITY RULES - {instance_name.upper()}")
    print("=" * 100)
    
    dataloader = Dataloader(test_instance)
    print(f"Dataset: {dataloader.num_instances} instances | Environment: {'Skip' if use_skip_env else ('Normal' if env_type == 'normal' else 'Variant')}")
    print("=" * 100)
    
    results = {}
    
    # Test từng agent
    for agent in agent_list:
        print(f"Đang test {agent.__name__}...")
        makespans, stats = test_priority_rule(agent, dataloader, env_type, use_skip_env)
        if stats:
            results[agent.__name__] = {'makespans': makespans, 'stats': stats}
    
    if not results:
        print("Không có kết quả để so sánh")
        return None
    
    # Hiển thị bảng so sánh
    print("\n" + "=" * 100)
    print(" " * 35 + "THỐNG KÊ MAKESPAN")
    print("=" * 100)
    print(f"{'Algorithm':<25} {'Mean':<15} {'Min':<15} {'Max':<15} {'Median':<15} {'Std':<15} {'Time(s)':<15}")
    print("-" * 100)
    
    for agent_name, data in results.items():
        s = data['stats']
        print(f"{agent_name:<25} {s['mean']:<15.2f} {s['min']:<15.2f} {s['max']:<15.2f} "
              f"{s['median']:<15.2f} {s['std']:<15.2f} {s['avg_time']:<15.4f}")
    
    # Tìm algorithm tốt nhất
    best_agent = min(results.items(), key=lambda x: x[1]['stats']['mean'])
    print("\n" + "-" * 100)
    print(f"✓ Algorithm tốt nhất: {best_agent[0]}")
    print(f"  Makespan trung bình: {best_agent[1]['stats']['mean']:.2f}")
    print("=" * 100)
    
    # Phân tích thống kê - kiểm tra sự khác biệt
    print("\n" + "=" * 100)
    print(" " * 30 + "PHÂN TÍCH THỐNG KÊ - KIỂM TRA SỰ KHÁC BIỆT")
    print("=" * 100)
    statistical_analysis(results, instance_name)
    
    # Tạo biểu đồ
    create_priority_rules_plots(results, instance_name)
    
    return results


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


def statistical_analysis(results, dataset_name=''):
    """
    Phân tích thống kê để kiểm tra sự khác biệt có ý nghĩa giữa các algorithms
    """
    if len(results) < 2:
        print("Cần ít nhất 2 algorithms để so sánh")
        return
    
    agent_names = list(results.keys())
    n_agents = len(agent_names)
    
    # 1. ANOVA test - kiểm tra xem có sự khác biệt tổng thể không
    print("\n1. KIỂM ĐỊNH ANOVA (One-way ANOVA)")
    print("-" * 100)
    makespan_groups = [results[name]['makespans'] for name in agent_names]
    f_stat, p_value_anova = f_oneway(*makespan_groups)
    print(f"F-statistic: {f_stat:.4f}")
    print(f"p-value: {p_value_anova:.6f}")
    if p_value_anova < 0.05:
        print("✓ CÓ sự khác biệt có ý nghĩa thống kê giữa các algorithms (p < 0.05)")
    else:
        print("✗ KHÔNG có sự khác biệt có ý nghĩa thống kê giữa các algorithms (p >= 0.05)")
    print()
    
    # 2. So sánh từng cặp (Pairwise comparisons)
    print("2. SO SÁNH TỪNG CẶP ALGORITHMS")
    print("-" * 100)
    print(f"{'Algorithm 1':<25} {'Algorithm 2':<25} {'Mean Diff':<15} {'p-value':<15} {'Significant':<15} {'Effect Size':<15}")
    print("-" * 100)
    
    comparisons = []
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            name1, name2 = agent_names[i], agent_names[j]
            data1 = np.array(results[name1]['makespans'])
            data2 = np.array(results[name2]['makespans'])
            
            # Paired t-test (vì cùng instances)
            t_stat, p_value = ttest_rel(data1, data2)
            
            # Wilcoxon signed-rank test (non-parametric, robust hơn)
            try:
                w_stat, p_value_wilcoxon = wilcoxon(data1, data2, alternative='two-sided')
            except:
                p_value_wilcoxon = p_value  # Fallback nếu có lỗi
            
            # Sử dụng p-value nhỏ hơn (conservative)
            p_value_final = min(p_value, p_value_wilcoxon)
            
            # Effect size (Cohen's d)
            d = cohens_d(data1, data2)
            effect_str = f"{d:.3f} ({interpret_effect_size(d)})"
            
            mean_diff = np.mean(data1) - np.mean(data2)
            significant = "✓ CÓ" if p_value_final < 0.05 else "✗ KHÔNG"
            
            comparisons.append({
                'alg1': name1,
                'alg2': name2,
                'mean_diff': mean_diff,
                'p_value': p_value_final,
                'effect_size': d,
                'significant': p_value_final < 0.05
            })
            
            print(f"{name1:<25} {name2:<25} {mean_diff:>+14.2f} {p_value_final:>14.6f} {significant:<15} {effect_str:<15}")
    
    print()
    
    # 3. Tóm tắt - algorithms nào tốt hơn đáng kể
    print("3. TÓM TẮT - ALGORITHMS TỐT HƠN ĐÁNG KỂ")
    print("-" * 100)
    
    # Đếm số lần mỗi algorithm tốt hơn đáng kể
    wins = {name: 0 for name in agent_names}
    losses = {name: 0 for name in agent_names}
    
    for comp in comparisons:
        if comp['significant']:
            if comp['mean_diff'] < 0:  # alg1 tốt hơn
                wins[comp['alg1']] += 1
                losses[comp['alg2']] += 1
            else:  # alg2 tốt hơn
                wins[comp['alg2']] += 1
                losses[comp['alg1']] += 1
    
    # Sắp xếp theo số lần thắng
    sorted_wins = sorted(wins.items(), key=lambda x: x[1], reverse=True)
    
    print("Số lần tốt hơn đáng kể so với algorithms khác:")
    for name, count in sorted_wins:
        win_rate = count / (n_agents - 1) * 100 if n_agents > 1 else 0
        print(f"  {name:<25}: {count:>2} lần ({win_rate:>5.1f}%)")
    
    print()
    
    # 4. Confidence Intervals cho mean makespan
    print("4. KHOẢNG TIN CẬY 95% CHO MAKESPAN TRUNG BÌNH")
    print("-" * 100)
    print(f"{'Algorithm':<25} {'Mean':<15} {'CI Lower':<15} {'CI Upper':<15} {'CI Width':<15}")
    print("-" * 100)
    
    for name in agent_names:
        makespans = np.array(results[name]['makespans'])
        mean = np.mean(makespans)
        std = np.std(makespans, ddof=1)
        n = len(makespans)
        se = std / np.sqrt(n)
        
        # 95% confidence interval
        t_critical = stats.t.ppf(0.975, df=n-1)
        ci_lower = mean - t_critical * se
        ci_upper = mean + t_critical * se
        ci_width = ci_upper - ci_lower
        
        print(f"{name:<25} {mean:>14.2f} {ci_lower:>14.2f} {ci_upper:>14.2f} {ci_width:>14.2f}")
    
    print()
    
    # 5. Effect size summary
    print("5. TỔNG KẾT EFFECT SIZE (Độ lớn của sự khác biệt)")
    print("-" * 100)
    print("Effect size (Cohen's d):")
    print("  |d| < 0.2: rất nhỏ (không đáng kể)")
    print("  0.2 ≤ |d| < 0.5: nhỏ")
    print("  0.5 ≤ |d| < 0.8: trung bình")
    print("  |d| ≥ 0.8: lớn (rất đáng kể)")
    print()
    
    large_effects = []
    for comp in comparisons:
        if comp['significant'] and abs(comp['effect_size']) >= 0.5:
            large_effects.append(comp)
    
    if large_effects:
        print("Các cặp có sự khác biệt LỚN (|d| ≥ 0.5):")
        for comp in large_effects:
            better = comp['alg1'] if comp['mean_diff'] < 0 else comp['alg2']
            worse = comp['alg2'] if comp['mean_diff'] < 0 else comp['alg1']
            print(f"  {better} tốt hơn {worse} (d = {comp['effect_size']:.3f})")
    else:
        print("Không có cặp nào có sự khác biệt lớn (|d| ≥ 0.5)")
    
    print("=" * 100)


def create_priority_rules_plots(results, dataset_name=''):
    """
    Tạo biểu đồ so sánh các priority rules
    """
    if not results:
        return
    
    os.makedirs('comparison_plots', exist_ok=True)
    
    agent_names = list(results.keys())
    n_agents = len(agent_names)
    
    # 1. Bar chart so sánh các metrics
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'So sánh Priority Rules - Dataset: {dataset_name}', fontsize=16, fontweight='bold')
    
    # 1.1 Makespan metrics
    ax1 = axes[0, 0]
    metrics = ['Mean', 'Min', 'Max', 'Median']
    x = np.arange(len(metrics))
    width = 0.8 / n_agents
    
    colors = plt.cm.Set3(np.linspace(0, 1, n_agents))
    for i, agent_name in enumerate(agent_names):
        values = [
            results[agent_name]['stats']['mean'],
            results[agent_name]['stats']['min'],
            results[agent_name]['stats']['max'],
            results[agent_name]['stats']['median']
        ]
        ax1.bar(x + i*width - width*(n_agents-1)/2, values, width, label=agent_name, color=colors[i], alpha=0.8)
    
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Makespan')
    ax1.set_title('So sánh Makespan Metrics')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 1.2 Std và Time
    ax2 = axes[0, 1]
    metrics2 = ['Std', 'Time (s)']
    x2 = np.arange(len(metrics2))
    for i, agent_name in enumerate(agent_names):
        values2 = [
            results[agent_name]['stats']['std'],
            results[agent_name]['stats']['avg_time']
        ]
        ax2.bar(x2 + i*width - width*(n_agents-1)/2, values2, width, label=agent_name, color=colors[i], alpha=0.8)
    
    ax2.set_xlabel('Metrics')
    ax2.set_ylabel('Giá trị')
    ax2.set_title('Độ ổn định và Thời gian')
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics2)
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # 1.3 Box plot
    ax3 = axes[1, 0]
    data_to_plot = [results[name]['makespans'] for name in agent_names]
    bp = ax3.boxplot(data_to_plot, labels=agent_names, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax3.set_ylabel('Makespan')
    ax3.set_title('Phân phối Makespan (Box Plot)')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # 1.4 Ranking chart
    ax4 = axes[1, 1]
    means = [results[name]['stats']['mean'] for name in agent_names]
    sorted_indices = np.argsort(means)
    sorted_names = [agent_names[i] for i in sorted_indices]
    sorted_means = [means[i] for i in sorted_indices]
    
    bars = ax4.barh(range(len(sorted_names)), sorted_means, color=colors[sorted_indices], alpha=0.8)
    ax4.set_yticks(range(len(sorted_names)))
    ax4.set_yticklabels(sorted_names)
    ax4.set_xlabel('Makespan trung bình')
    ax4.set_title('Xếp hạng Algorithms (tốt nhất → tệ nhất)')
    ax4.grid(True, alpha=0.3, axis='x')
    
    # Thêm giá trị trên bars
    for i, (bar, mean) in enumerate(zip(bars, sorted_means)):
        ax4.text(mean, i, f' {mean:.2f}', va='center')
    
    plt.tight_layout()
    plot_path = f'comparison_plots/priority_rules_{dataset_name}.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Đã lưu biểu đồ: {plot_path}")
    plt.close()
    
    # 2. Biểu đồ so sánh từng instance
    if len(results) >= 2:
        fig2, ax = plt.subplots(figsize=(14, 6))
        first_agent = agent_names[0]
        n_instances = len(results[first_agent]['makespans'])
        instance_indices = np.arange(n_instances)
        
        for agent_name in agent_names:
            makespans = results[agent_name]['makespans']
            ax.plot(instance_indices, makespans, 'o-', label=agent_name, alpha=0.7, markersize=3)
        
        ax.set_xlabel('Instance Index')
        ax.set_ylabel('Makespan')
        ax.set_title(f'So sánh Makespan từng Instance - {dataset_name}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path2 = f'comparison_plots/priority_rules_instances_{dataset_name}.png'
        plt.savefig(plot_path2, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu biểu đồ: {plot_path2}")
        plt.close()
    
    # 3. Biểu đồ Confidence Intervals
    if len(results) >= 2:
        fig3, ax = plt.subplots(figsize=(12, 8))
        means = []
        ci_lowers = []
        ci_uppers = []
        labels = []
        
        plot_colors = plt.cm.Set3(np.linspace(0, 1, len(agent_names)))
        
        for name in agent_names:
            makespans = np.array(results[name]['makespans'])
            mean = np.mean(makespans)
            std = np.std(makespans, ddof=1)
            n = len(makespans)
            se = std / np.sqrt(n)
            t_critical = stats.t.ppf(0.975, df=n-1)
            ci_lower = mean - t_critical * se
            ci_upper = mean + t_critical * se
            
            means.append(mean)
            ci_lowers.append(ci_lower)
            ci_uppers.append(ci_upper)
            labels.append(name)
        
        x_pos = np.arange(len(labels))
        errors = [[m - l for m, l in zip(means, ci_lowers)], 
                  [u - m for u, m in zip(ci_uppers, means)]]
        
        bars = ax.barh(x_pos, means, xerr=errors, capsize=5, alpha=0.7, color=plot_colors)
        ax.set_yticks(x_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel('Makespan (với 95% Confidence Interval)')
        ax.set_title(f'Khoảng tin cậy 95% cho Makespan trung bình - {dataset_name}')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Thêm giá trị trên bars
        for i, (bar, mean, ci_l, ci_u) in enumerate(zip(bars, means, ci_lowers, ci_uppers)):
            ax.text(mean, i, f' {mean:.2f}', va='center', fontweight='bold')
            ax.text(ci_l, i, f'[{ci_l:.1f}', va='center', ha='right', fontsize=8, alpha=0.7)
            ax.text(ci_u, i, f'{ci_u:.1f}]', va='center', ha='left', fontsize=8, alpha=0.7)
        
        plt.tight_layout()
        plot_path3 = f'comparison_plots/priority_rules_ci_{dataset_name}.png'
        plt.savefig(plot_path3, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu biểu đồ: {plot_path3}")
        plt.close()


# Test configuration
agent_list = [SPT_agent, LFT_agent, LST_agent, GRPW_agent, MTS_agent]
if_variant = False
use_skip_env = False  # Sử dụng Skip environment giống như PPO/DQN

# RCPSP dataset - chỉ test trên set_30, set_60, set_90, set_120
test_instances = [test_set_30, test_set_60, test_set_90, test_set_120]
instance_names = ['set_30', 'set_60', 'set_90', 'set_120']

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
    compare_priority_rules(agent_list, test_instance, env_type, name, use_skip_env)
