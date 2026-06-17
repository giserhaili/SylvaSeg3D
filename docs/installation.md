# Installation

SylvaSeg3D is built on the [OpenMMLab](https://github.com/open-mmlab) stack
(MMEngine / MMCV / MMDetection / MMDetection3D) together with sparse-convolution
and point-cloud extensions. Version compatibility between PyTorch, CUDA, MMCV,
spconv and MinkowskiEngine is strict — using mismatched versions is the most
common source of install failures.

> Recommended: reproduce the exact environment used for training via the Docker
> image / `requirements.txt` pinned to your versions. The steps below are a
> reference template — adjust versions to your CUDA/PyTorch build.

## 1. Create environment

```bash
conda create -n sylvaseg3d python=3.10 -y
conda activate sylvaseg3d
```

## 2. Install PyTorch (match your CUDA)

```bash
# Example for CUDA 12.1 — change to your CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 3. Install OpenMMLab packages

```bash
pip install -U openmim
mim install mmengine "mmcv>=2.0.0" "mmdet>=3.0.0" "mmdet3d>=1.1.0"
```

## 4. Install sparse-conv / point-cloud extensions

```bash
# spconv — pick the wheel matching your CUDA, e.g. cu120
pip install spconv-cu120

# torch-scatter / torch-cluster / torch-points-kernels (match torch + CUDA)
pip install torch-scatter torch-cluster torch-points-kernels

# MinkowskiEngine — build from source
pip install git+https://github.com/NVIDIA/MinkowskiEngine.git
```

## 5. Remaining Python deps

```bash
pip install -r requirements.txt
```

## 6. Make the custom package importable

The configs use `custom_imports = dict(imports=['oneformer3d'])`, so the
`code/` directory must be on the Python path. Run all commands from inside
`code/`, or export it explicitly:

```bash
cd code
export PYTHONPATH=$PWD:$PYTHONPATH
```
