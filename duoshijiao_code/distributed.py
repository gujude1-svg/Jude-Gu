
import os
import torch
import torch.distributed as dist

try:
    import torch_npu
except ImportError:
    pass 

def setup_ddp():
    if "LOCAL_RANK" not in os.environ:
        return False
    
    
    dist.init_process_group(backend="hccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    return True

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0

if __name__ == "__main__":
    print("正在验证分布式工具模块...")
    try:
        import torch_npu
        is_npu_available = torch.npu.is_available()
        print(f"torch_npu 导入成功，NPU 可用状态: {is_npu_available}")
        if is_npu_available:
            print(f"NPU 设备数量: {torch.npu.device_count()}")
    except ImportError:
        print("警告: 当前环境未安装 torch_npu")