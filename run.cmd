@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
.venv\Scripts\python -m pip install numpy pandas pillow scikit-learn tqdm matplotlib || exit /b 1
.venv\Scripts\python -c "import torch; print(torch.cuda.get_device_name(0))" || exit /b 1
if not exist data\archive\images\Images\n02091134-whippet\n02091134_4470.jpg (
curl.exe -fL --retry 2 -o stanford-dogs.zip https://www.kaggle.com/api/v1/datasets/download/jessicali9530/stanford-dogs-dataset || exit /b 1
.venv\Scripts\python -m zipfile -e stanford-dogs.zip data\archive || exit /b 1
)
.venv\Scripts\python train.py --run pretrained_adam --pretrained --optimizer adam || exit /b 1
.venv\Scripts\python train.py --run pretrained_adamw --pretrained --optimizer adamw || exit /b 1
.venv\Scripts\python train.py --run scratch_adam --optimizer adam || exit /b 1
.venv\Scripts\python evaluate.py || exit /b 1
.venv\Scripts\python plot_history.py || exit /b 1
