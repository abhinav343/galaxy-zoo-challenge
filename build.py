"""Make the Kaggle notebook folder for one run.

    python build.py smoke|smoke2|probe|train|rescue
    python build.py stage2 [rescue]     # where the stage 1 predictions come from: train (default) or rescue

Set KAGGLE_USERNAME to your own account first.
"""
import json, os, pathlib, sys

USER = os.environ["KAGGLE_USERNAME"]
STAGE1 = sys.argv[2] if len(sys.argv) > 2 else "train"

HERE = pathlib.Path(__file__).parent
BASE = dict(size=160, fov=240, batch=128, epochs=80, warmup=3.0, lr=1.5e-3, wd=0.05, dropout=0.3,
            drop_path=0.15, ema=0.9998, seed=1, workers=2, views=12, test=True)


def job(tag, model, **kw):
    return {**BASE, "tag": tag, "model": model, **kw}


# Two different families, so that their mistakes differ and the average gains more.
RESNET = "resnet50d"
EFFNET = "tf_efficientnetv2_s"
PAIR = [("a_resnet", RESNET), ("b_effnet", EFFNET)]

RUNS = {
    # CPU, fake images: does every step work, with both model families?
    "smoke": dict(synthetic=True, gpu=False, jobs=[
        job(t, m, size=64, batch=16, epochs=2, views=3, warmup=0.5) for t, m in PAIR]),
    # CPU, fake images: stage 2 on top of the smoke run, and the code that fits the length to the time allowed
    "smoke2": dict(synthetic=True, gpu=False, sources=[f"{USER}/galaxy-zoo-smoke"],
                   earlier=["a_resnet", "b_effnet"], jobs=[
        job("c_resnet", RESNET, size=64, batch=16, epochs=2, views=3, warmup=0.5, pseudo=0.5, seed=2, overflow_at=5),
        job("e_timed", "resnet10t", size=32, batch=4, epochs=60, views=1, warmup=12.0, minutes=8, reserve=1)]),
    # CPU, real images: unpacking, reading speed, a picture of the inputs
    "probe": dict(synthetic=False, gpu=False, probe=True, jobs=[]),
    # GPU stage 1: contest labels only. Length is fitted to the time allowed.
    "train": dict(synthetic=False, gpu=True, jobs=[
        job(t, m, epochs=60, minutes=195, reserve=16, stop_above=0.105) for t, m in PAIR]),
    # CPU: redo the few stage 1 rows that overflowed in 16-bit arithmetic, then make the stage 1 blend
    "rescue": dict(synthetic=False, gpu=False, datasets=[f"{USER}/galaxy-zoo-stage1-files"], rescue="b_effnet",
                   earlier=["a_resnet", "b_effnet"], jobs=[]),
    # GPU stage 2: new networks, with the stage 1 blend's predictions on half of the test images added each epoch
    "stage2": dict(synthetic=False, gpu=True, sources=[f"{USER}/galaxy-zoo-{STAGE1}"],
                   earlier=["a_resnet", "b_effnet"], jobs=[
        job("c_resnet", RESNET, epochs=60, minutes=235, reserve=16, stop_above=0.105, pseudo=0.5, seed=2),
        # lower rate than stage 1, where this network's training error kept jumping back up
        job("d_effnet", EFFNET, lr=5e-4, epochs=60, minutes=235, reserve=16, stop_above=0.105, pseudo=0.5, seed=2)]),
}

name = sys.argv[1]
run = dict(RUNS[name], name=name)
src = (HERE / "gz.py").read_text(encoding="utf-8")
marker = 'RUN = {"name": "smoke", "synthetic": True, "jobs": []}'
assert src.count(marker) == 1
out = HERE / f"k_{name}"
out.mkdir(exist_ok=True)
(out / "gz.py").write_text(src.replace(marker, "RUN = " + repr(run)), encoding="utf-8")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{USER}/galaxy-zoo-{name}", "title": f"galaxy zoo {name}", "code_file": "gz.py",
    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": run["gpu"],
    **({"machine_shape": "NvidiaTeslaT4"} if run["gpu"] else {}),
    "enable_internet": True, "dataset_sources": run.get("datasets", []), "kernel_sources": run.get("sources", []),
    "competition_sources": [] if run["synthetic"] else ["galaxy-zoo-the-galaxy-challenge"]}, indent=1))
print("built", out)
