"""Run all methods on the fixed WSe₂ benchmark, then score and plot."""

import json
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import checkpoints
import adaptive
import fshnet
import graph
from inputs import ROOT, image, FitError
from interpolation import interpolate
from sampling import FIELDS, RATES, TRIALS, observation, view_id

OUT = ROOT / "results"


def fit(data, mask):
    table, info = adaptive.detect(data, mask)
    table["score"] = 1 - table.p_intact
    largest = max(1 - group["fractions"][0] for group in info["populations"].values())
    info["max_defect_fraction"] = largest
    if largest > 0.25:
        info["failure"] = "Fitted minority fraction above 25%"
    return table, info


def record(folder, name, method, *args):
    """Preserve raw calls even on population rejection. Evaluation applies the guard."""
    start = perf_counter()
    try:
        table, info = method(*args)
    except (FitError, np.linalg.LinAlgError) as error:
        table = pd.DataFrame(columns=["x", "y", "score", "called", "usable"])
        info = {"failure": str(error)}
    info["seconds"] = perf_counter() - start
    table.to_csv(folder / f"{name}.csv.gz", index=False)
    (folder / f"{name}.json").write_text(json.dumps(info, indent=2))
    print(
        folder.name,
        name,
        round(info["seconds"], 2),
        info.get("failure", ""),
        flush=True,
    )


def classify(obs, mask, model):
    return graph.predict(obs, mask, model), {}


def reconstruct(folder, method, *args):
    start = perf_counter()
    result = method(*args)
    elapsed = perf_counter() - start
    if folder.name == view_id(FIELDS[0], 8, 0.25, 0):
        np.save(folder / (method.__name__ + ".npy"), result.astype("float32"))
    try:
        table, metadata = fit(result, None)
    except (FitError, np.linalg.LinAlgError) as error:
        raise FitError(f"After reconstruction ({elapsed:.3f}s): {error}") from error
    metadata["reconstruction_seconds"] = elapsed
    return table, metadata


def run_view(k, block, f, rep, model, directory):
    folder = OUT / view_id(k, block, f, rep)
    folder.mkdir(parents=True, exist_ok=True)
    if checkpoints.restore(directory, folder):
        return
    obs, mask, channels = observation(image(k), k, f, rep=rep)
    np.savez_compressed(folder / "mask.npz", channels=np.packbits(channels, axis=-1))
    record(folder, "Adaptive", fit, obs, mask)
    record(folder, "Graph", classify, obs, mask, model)
    if f < 1:
        record(folder, "Interpolation", reconstruct, folder, interpolate, obs, mask, f)
        record(
            folder,
            "FSHNet Native",
            reconstruct,
            folder,
            fshnet.fshnet_native,
            obs,
            mask,
            [9125, 4, k, rep, round(f * 64)],
        )
        record(
            folder,
            "FSHNet Half",
            reconstruct,
            folder,
            fshnet.fshnet_halfres,
            obs,
            mask,
            channels,
        )

    checkpoints.save(directory, folder)


def package_results(directory):
    """Publish only figures, tables and run metadata. Keep site-level caches local."""
    archive = ROOT / "WSe2-results.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file() and path.suffix in {".csv", ".png", ".json"}:
                z.write(path, path.name)
    checkpoints.publish(archive, directory / archive.name)
    print("Saved", directory / archive.name)


def main():
    import annotation_audit
    import evaluation
    import visualization

    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    import importlib.metadata as md
    import platform

    run = dict(
        commit=subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        if (ROOT / ".git").exists()
        else "local copy",
        match_radius_px=4,
        sampling_seed=9125,
        fields=FIELDS,
        views=TRIALS,
        device=str(fshnet.device),
        python=platform.python_version(),
        versions={
            name: md.version(name)
            for name in (
                "numpy",
                "scipy",
                "torch",
                "pillow",
                "matplotlib",
                "pandas",
                "threadpoolctl",
            )
        },
    )
    directory = checkpoints.checkpoint_directory(run)
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    models = {f: graph.load_model(f) for f in RATES}
    with threadpool_limits(1, user_api="blas"):
        for index, k in enumerate(FIELDS, 1):
            print(f"Field {index}/{len(FIELDS)} (image {k})", flush=True)
            for block, f, rep in TRIALS:
                run_view(k, block, f, rep, models[f], directory)
    evaluation.evaluate(OUT)
    visualization.plot(OUT)
    annotation_audit.review(OUT)
    package_results(directory)


if __name__ == "__main__":
    main()
