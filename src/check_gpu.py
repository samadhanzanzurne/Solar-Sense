"""
src/check_gpu.py
----------------
Quick sanity-check: prints PyTorch version, CUDA availability, device name,
and CUDA toolkit version.

Usage:
    python src/check_gpu.py
"""

import sys


def main() -> None:
    try:
        import torch
    except ImportError:
        print("ERROR: torch is not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    print("=" * 50)
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"  Device count    : {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU [{i}]         : {props.name}")
            print(f"  VRAM [{i}]        : {props.total_memory / 1e9:.1f} GB")
        print(f"  CUDA version    : {torch.version.cuda}")
    else:
        print("  WARNING: No CUDA GPU detected - training will be CPU-only.")
        print("  Install PyTorch with CUDA 12.x:")
        print("    pip install torch --extra-index-url https://download.pytorch.org/whl/cu121")

    print("=" * 50)


if __name__ == "__main__":
    main()
