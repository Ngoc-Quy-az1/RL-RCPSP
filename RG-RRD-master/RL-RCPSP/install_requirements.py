# Script kiểm tra và cài đặt các thư viện cần thiết
import subprocess
import sys

def check_and_install(package_name, import_name=None):
    """Kiểm tra và cài đặt package nếu chưa có"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"✓ {package_name} đã được cài đặt")
        return True
    except ImportError:
        print(f"✗ {package_name} chưa được cài đặt. Đang cài đặt...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
            print(f"✓ Đã cài đặt {package_name} thành công!")
            return True
        except subprocess.CalledProcessError:
            print(f"✗ Không thể cài đặt {package_name}")
            return False

def main():
    print("=" * 60)
    print("KIỂM TRA VÀ CÀI ĐẶT CÁC THƯ VIỆN CẦN THIẾT")
    print("=" * 60)
    
    packages = [
        ("torch", "torch"),
        ("numpy", "numpy"),
        ("tqdm", "tqdm"),
        ("tensorboard", "tensorboard"),
    ]
    
    all_ok = True
    for package, import_name in packages:
        if not check_and_install(package, import_name):
            all_ok = False
    
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ TẤT CẢ CÁC THƯ VIỆN ĐÃ SẴN SÀNG!")
        print("=" * 60)
        
        # Kiểm tra CUDA
        try:
            import torch
            if torch.cuda.is_available():
                print(f"✓ CUDA có sẵn: {torch.cuda.get_device_name(0)}")
            else:
                print("⚠ CUDA không có sẵn (sẽ chạy trên CPU, chậm hơn)")
        except:
            pass
    else:
        print("✗ CÓ LỖI KHI CÀI ĐẶT. Vui lòng cài đặt thủ công:")
        print("  pip install torch numpy tqdm tensorboard")
        print("=" * 60)

if __name__ == "__main__":
    main()

