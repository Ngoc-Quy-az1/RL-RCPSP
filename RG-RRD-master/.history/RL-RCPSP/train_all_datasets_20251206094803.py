# Train DQN cho tất cả datasets tự động
import subprocess
import sys

datasets = ['set_30', 'set_60', 'set_90', 'set_120', 'set_mix']

print("=" * 60)
print("TRAIN DQN CHO TẤT CẢ DATASETS")
print("=" * 60)
print(f"Sẽ train {len(datasets)} datasets: {', '.join(datasets)}")
print("=" * 60)

for i, dataset in enumerate(datasets, 1):
    print(f"\n[{i}/{len(datasets)}] Đang train {dataset}...")
    print("-" * 60)
    
    try:
        result = subprocess.run(
            [sys.executable, "dqn.py", "--use_dataset", dataset],
            check=True
        )
        print(f"✓ Hoàn thành {dataset}")
    except subprocess.CalledProcessError as e:
        print(f"✗ Lỗi khi train {dataset}: {e}")
        print("Tiếp tục với dataset tiếp theo...")
    except KeyboardInterrupt:
        print(f"\nĐã dừng. Đã train {i-1}/{len(datasets)} datasets")
        break

print("\n" + "=" * 60)
print("HOÀN TẤT!")
print("=" * 60)

