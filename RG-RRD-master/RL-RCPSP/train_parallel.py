# Chạy song song PPO và DQN
import subprocess
import sys
import time
import os
import threading
from Params import args


def train_ppo():
    """Chạy training PPO"""
    print("Bắt đầu training PPO...")
    process = subprocess.Popen([sys.executable, "ppo.py"], 
                               stdout=subprocess.PIPE, 
                               stderr=subprocess.STDOUT,
                               text=True,
                               bufsize=1,
                               universal_newlines=True)
    return process


def train_dqn():
    """Chạy training DQN"""
    print("Bắt đầu training DQN...")
    process = subprocess.Popen([sys.executable, "dqn.py"], 
                               stdout=subprocess.PIPE, 
                               stderr=subprocess.STDOUT,
                               text=True,
                               bufsize=1,
                               universal_newlines=True)
    return process


def monitor_process(process, name):
    """Monitor một process và in output (sử dụng threading)"""
    try:
        for line in iter(process.stdout.readline, ''):
            if line:
                print(f"[{name}] {line.rstrip()}")
        process.stdout.close()
    except Exception as e:
        print(f"[{name} Monitor Error] {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Chạy song song PPO và DQN")
    print("=" * 60)
    print(f"Dataset: {args.use_dataset}")
    print(f"GNN layers: {args.gnn_layer}")
    print(f"Feature extract layers: {args.fea_extract_layer}")
    print(f"Total timesteps: {args.total_timesteps}")
    print("=" * 60)
    
    # Tạo thư mục saves nếu chưa có
    os.makedirs("saves", exist_ok=True)
    os.makedirs("runs", exist_ok=True)
    
    # Khởi động cả hai process
    ppo_process = train_ppo()
    time.sleep(2)  # Đợi một chút để PPO khởi động
    dqn_process = train_dqn()
    
    print("\nCả hai thuật toán đang chạy song song...")
    print("Sử dụng Ctrl+C để dừng cả hai process\n")
    
    try:
        # Monitor cả hai process bằng threading (tương thích Windows)
        ppo_thread = threading.Thread(target=monitor_process, args=(ppo_process, "PPO"), daemon=True)
        dqn_thread = threading.Thread(target=monitor_process, args=(dqn_process, "DQN"), daemon=True)
        
        ppo_thread.start()
        dqn_thread.start()
        
        # Đợi cả hai process hoàn thành
        ppo_process.wait()
        dqn_process.wait()
        
        # Đợi threads hoàn thành
        ppo_thread.join(timeout=1)
        dqn_thread.join(timeout=1)
        
        print("\n" + "=" * 60)
        print("Cả hai thuật toán đã hoàn thành!")
        print("=" * 60)
        print(f"PPO return code: {ppo_process.returncode}")
        print(f"DQN return code: {dqn_process.returncode}")
        
    except KeyboardInterrupt:
        print("\n\nĐang dừng cả hai process...")
        try:
            ppo_process.terminate()
            dqn_process.terminate()
            ppo_process.wait(timeout=5)
            dqn_process.wait(timeout=5)
        except:
            ppo_process.kill()
            dqn_process.kill()
        print("Đã dừng cả hai process.")

