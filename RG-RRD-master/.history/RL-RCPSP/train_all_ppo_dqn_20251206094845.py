# Train cả PPO và DQN cho tất cả datasets tự động
import subprocess
import sys
import time

datasets = ['set_30', 'set_60', 'set_90', 'set_120', 'set_mix']
algorithms = ['ppo', 'dqn']

print("=" * 60)
print("TRAIN CẢ PPO VÀ DQN CHO TẤT CẢ DATASETS")
print("=" * 60)
print(f"Sẽ train {len(algorithms)} thuật toán x {len(datasets)} datasets = {len(algorithms) * len(datasets)} lần train")
print("=" * 60)

total = len(algorithms) * len(datasets)
current = 0

for algo in algorithms:
    print(f"\n{'='*60}")
    print(f"THUẬT TOÁN: {algo.upper()}")
    print(f"{'='*60}")
    
    for i, dataset in enumerate(datasets, 1):
        current += 1
        print(f"\n[{current}/{total}] Đang train {algo.upper()} - {dataset}...")
        print("-" * 60)
        
        script = f"{algo}.py"
        try:
            result = subprocess.run(
                [sys.executable, script, "--use_dataset", dataset],
                check=True
            )
            print(f"✓ Hoàn thành {algo.upper()} - {dataset}")
        except subprocess.CalledProcessError as e:
            print(f"✗ Lỗi khi train {algo} - {dataset}: {e}")
            print("Tiếp tục với dataset tiếp theo...")
        except KeyboardInterrupt:
            print(f"\nĐã dừng. Đã train {current-1}/{total} lần")
            sys.exit(0)
        
        # Nghỉ một chút giữa các lần train
        if current < total:
            time.sleep(2)

print("\n" + "=" * 60)
print("HOÀN TẤT TẤT CẢ!")
print("=" * 60)
print(f"Đã train {total} models:")
for algo in algorithms:
    for dataset in datasets:
        print(f"  - {algo}_{dataset}")

