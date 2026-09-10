"""
[파일 역할]
    "지금 이 코드가 내 컴퓨터에서, 내 그래픽카드로 돌고 있는가"를 눈으로 확인한다.
    파일을 열고 ▶ 버튼을 누르면 된다. 학습은 하지 않으며 1분 안에 끝난다.

    확인 순서
      1) 인터프리터  어떤 파이썬이 돌고 있고, VSCode 설정과 일치하는가
      2) CUDA        드라이버·torch 빌드·GPU 인식 상태
      3) 실제 계산    진짜 모델을 GPU에 올려 학습 1스텝을 돌려본다
      4) 데이터      로컬에 wav 파일이 실제로 있는가
      5) DataLoader  워커 수에 따른 속도

    노트북(.ipynb)을 열면 캐글에서 실행됐던 출력이 그대로 저장되어 보인다.
    'saved: /kaggle/working/submission.csv' 같은 줄이 그렇다. 그건 로컬 실행
    결과가 아니다. 이 파일은 그런 착각이 불가능하도록 실행 중인 값만 찍는다.

[주요 함수/로직]
    check_interpreter : sys.executable과 .vscode/settings.json의
                        python.defaultInterpreterPath를 비교한다. 다르면 경고한다.
                        VSCode는 예전에 고른 인터프리터를 기억하므로, 설정 파일과
                        실제 실행이 다를 수 있다.
    check_cuda        : nvidia-smi로 드라이버를, torch로 빌드와 인식 상태를 본다.
    check_real_model  : "CUDA 사용 가능 True"만으로는 부족하다. engine.py가 쓰는
                        실제 모델을 만들어 GPU에 올리고 역전파까지 한 번 돌린다.
                        파라미터가 cuda에 있는지, GPU 메모리가 늘었는지 확인한다.
    check_data        : 데이터 폴더와 wav 파일 개수.
    check_loader      : 워커 0과 4의 처리 속도 비교.

[데이터 소스 / 의존성]
    torch, numpy / ../train_audio, ../test_audio, ../.vscode/settings.json
    engine, gunwoo (실제 모델과 DataLoader를 가져오는 데만 쓴다)

[알려진 한계]
    - DataLoader 속도는 다른 학습이 동시에 돌고 있으면 낮게 나온다. 비율만 보면 된다.
    - nvidia-smi가 없는 환경에서는 그 항목만 건너뛴다.
    - VSCode가 실제로 어떤 인터프리터를 쓰는지는 settings.json이 아니라 작업영역
      저장소에 기억된다. 여기서는 실행 중인 sys.executable을 기준으로 판단한다.
"""

import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
HERE = Path(__file__).resolve().parent
os.environ.setdefault("KAGGLE_DATA_DIR", str(HERE.parent))
os.environ.setdefault("KAGGLE_WORK_DIR", str(HERE / "out"))
sys.path.insert(0, str(HERE))

OK = "[정상]"
BAD = "[문제]"


def section(title):
    print()
    print("=" * 64)
    print(f"  {title}")
    print("=" * 64)


def check_interpreter():
    section("1. 어떤 파이썬이 돌고 있는가")
    running = Path(sys.executable)
    on_kaggle = Path("/kaggle").exists() or "KAGGLE_URL_BASE" in os.environ

    print(f"  실행 중인 파이썬 : {running}")
    print(f"  버전             : {sys.version.split()[0]}")
    print(f"  컴퓨터           : {socket.gethostname()} ({platform.system()} {platform.release()})")
    print(f"  작업 폴더        : {os.getcwd()}")

    print()
    if on_kaggle:
        print(f"  {BAD} 캐글 서버에서 실행 중입니다. 로컬이 아닙니다.")
        return False

    # VSCode 설정에 적힌 인터프리터와 비교한다.
    settings = HERE.parent / ".vscode" / "settings.json"
    configured = None
    if settings.exists():
        try:
            raw = settings.read_text(encoding="utf-8")
            configured = json.loads(raw).get("python.defaultInterpreterPath")
        except Exception as error:
            print(f"  (settings.json을 읽지 못했습니다: {type(error).__name__})")

    if configured:
        print(f"  VSCode 설정값    : {configured}")
        same = Path(configured).resolve() == running.resolve()
        if same:
            print(f"  {OK} 설정과 실행이 일치합니다.")
        else:
            print(f"  {BAD} 설정과 다른 파이썬이 돌고 있습니다.")
            print("        VSCode는 예전에 고른 인터프리터를 기억합니다.")
            print("        Ctrl+Shift+P -> Python: Select Interpreter 에서 다시 고르세요.")
    else:
        print("  (VSCode 설정에 인터프리터 경로가 없습니다)")

    if "WindowsApps" in str(running):
        print(f"  {BAD} 윈도우 스토어 파이썬 껍데기입니다. 아나콘다 경로를 골라야 합니다.")
        return False
    return True


def check_cuda():
    section("2. CUDA 상태")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        line = out.stdout.strip()
        print(f"  드라이버(nvidia-smi) : {line if line else '응답 없음'}")
    except FileNotFoundError:
        print("  드라이버(nvidia-smi) : 명령을 찾을 수 없음 (드라이버 미설치 가능)")
    except Exception as error:
        print(f"  드라이버(nvidia-smi) : 확인 실패 ({type(error).__name__})")

    import torch

    print(f"  torch 버전           : {torch.__version__}")
    print(f"  torch의 CUDA 빌드    : {torch.version.cuda}")
    print(f"  cuDNN                : {torch.backends.cudnn.version()}")
    print(f"  torch.cuda.is_available() : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print()
        print(f"  {BAD} torch가 GPU를 못 씁니다. 원인은 대개 둘 중 하나입니다.")
        print("        - CPU 전용 torch가 깔려 있다 (버전에 +cpu가 붙음)")
        print("        - 인터프리터를 잘못 골랐다")
        return False

    print(f"  인식된 GPU 개수      : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"    [{i}] {p.name}  메모리 {p.total_memory / 1e9:.1f} GB  "
              f"연산능력 {p.major}.{p.minor}")
    print()
    print(f"  {OK} torch가 GPU를 인식하고 있습니다.")
    return True


def check_real_model():
    """'사용 가능 True'만으로는 부족하다. 진짜 모델로 학습 1스텝을 돌려본다."""
    section("3. 실제 모델이 GPU에서 도는가")
    import torch

    if not torch.cuda.is_available():
        print(f"  {BAD} GPU를 못 써서 건너뜁니다.")
        return False

    import engine

    print(f"  engine.py가 쓸 장치 : {engine.T.DEVICE}")
    if engine.T.DEVICE.type != "cuda":
        print(f"  {BAD} 학습이 CPU에서 돌게 됩니다.")
        return False

    config, _ = engine.resolve_config("v1")
    shape = engine.input_shape_of(config)
    model = engine.build_model(config, shape[0]).to(engine.T.DEVICE)

    before = torch.cuda.memory_allocated(0) / 1e6
    x = torch.randn(8, *shape, device=engine.T.DEVICE)
    y = torch.randint(0, 8, (8,), device=engine.T.DEVICE)
    z = torch.randint(0, 25, (8,), device=engine.T.DEVICE)

    optimizer = torch.optim.AdamW(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()
    optimizer.zero_grad()
    class_logits, azimuth_logits = model(x)
    loss = criterion(class_logits, y) + criterion(azimuth_logits, z)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    after = torch.cuda.memory_allocated(0) / 1e6

    param_device = next(model.parameters()).device
    print(f"  입력 크기           : {shape}")
    print(f"  모델 파라미터 위치   : {param_device}")
    print(f"  출력 텐서 위치      : {class_logits.device}")
    print(f"  손실값              : {float(loss):.4f}  (역전파까지 정상)")
    print(f"  GPU 메모리          : {before:.1f} MB -> {after:.1f} MB")

    # 속도 비교 — 같은 모델을 CPU에서도 돌려본다.
    print()
    print("  같은 모델로 순전파 20회 비교")
    model_cpu = engine.build_model(config, shape[0]).eval()
    x_cpu = x.cpu()
    with torch.inference_mode():
        for _ in range(2):
            model_cpu(x_cpu)
        start = time.time()
        for _ in range(20):
            model_cpu(x_cpu)
        cpu_time = (time.time() - start) / 20

        model.eval()
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        gpu_time = (time.time() - start) / 20

    print(f"    CPU : {cpu_time * 1000:7.2f} ms")
    print(f"    GPU : {gpu_time * 1000:7.2f} ms   ->  GPU가 {cpu_time / gpu_time:.1f}배 빠름")
    print()
    name = torch.cuda.get_device_name(0)
    print(f"  {OK} {name} 가 실제 학습 계산에 쓰이고 있습니다.")
    return True


def check_data():
    section("4. 데이터가 로컬에 있는가")
    data = Path(os.environ["KAGGLE_DATA_DIR"])
    print(f"  데이터 폴더 : {data}")
    if not data.exists():
        print(f"  {BAD} 폴더가 없습니다.")
        return False
    ok = True
    for name in ("train.csv", "test.csv", "class_map.csv", "sample_submission.csv"):
        path = data / name
        exists = path.exists()
        ok &= exists
        size = f"{path.stat().st_size / 1024:.0f} KB" if exists else "-"
        print(f"    [{'O' if exists else 'X'}] {name:<24} {size}")
    for name, expected in (("train_audio", 12000), ("test_audio", 5000)):
        folder = data / name
        count = len(list(folder.glob("*.wav"))) if folder.exists() else 0
        ok &= count == expected
        print(f"    [{'O' if count == expected else 'X'}] {name:<24} "
              f"wav {count}개 (기대 {expected}개)")
    return ok


def check_loader():
    section("5. DataLoader 워커 수에 따른 속도")
    os.environ["NOTEBOOK_NUM_WORKERS"] = "0"
    from torch.utils.data import DataLoader

    import gunwoo as T

    print()
    results = {}
    for workers in (0, 4):
        try:
            loader = DataLoader(T.train_dataset, batch_size=32, shuffle=True,
                                num_workers=workers, persistent_workers=workers > 0)
            iterator = iter(loader)
            for _ in range(3):
                next(iterator)
            start, total = time.time(), 0
            for _ in range(15):
                total += len(next(iterator)["features"])
            elapsed = time.time() - start
            results[workers] = total / elapsed
            print(f"    워커 {workers}: {total / elapsed:7.1f} 표본/초")
            del iterator, loader
        except Exception as error:
            print(f"    워커 {workers}: 실패 - {type(error).__name__}: {str(error)[:70]}")
    if 0 in results and 4 in results:
        print()
        print(f"  워커 4가 워커 0보다 {results[4] / results[0]:.1f}배 빠름")
        print("  -> 버전 파일의 WORKERS를 4로 두세요.")
    print()
    print("  (다른 학습이 동시에 돌고 있으면 절대값은 낮게 나옵니다. 비율만 보세요.)")


def main():
    print()
    print("로컬 GPU 점검 —", time.strftime("%Y-%m-%d %H:%M:%S"))
    local = check_interpreter()
    cuda = check_cuda()
    real = check_real_model() if cuda else False
    data = check_data()
    if cuda:
        check_loader()

    section("정리")
    for label, value in (("로컬에서 실행", local), ("CUDA 인식", cuda),
                         ("실제 모델이 GPU에서 학습", real), ("데이터 완비", data)):
        print(f"  {'O' if value else 'X'}  {label}")
    print()
    if local and cuda and real and data:
        print("  전부 정상입니다. v1_fulldata.py 나 v2_swap.py 를 열고 ▶ 를 누르세요.")
    else:
        print("  X 표시된 항목의 위 안내를 먼저 해결하세요.")
    print()


if __name__ == "__main__":
    main()
