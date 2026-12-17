"""Check that every library the app needs can be loaded on this computer.

    python -m heartsense.web.check
"""
import importlib

NEEDED = ["numpy", "scipy.signal", "scipy.ndimage", "scipy.special", "torch", "pandas", "fastapi", "uvicorn",
          "python_multipart"]
MRI = ["PIL.Image", "nibabel", "monai.networks.nets", "monai.transforms", "monai.inferers"]
TRAINING = ["sklearn.metrics", "matplotlib.pyplot", "seaborn", "wfdb"]


def main() -> None:
    for title, names in (("The app", NEEDED), ("Heart MRI page", MRI), ("Training only", TRAINING)):
        print(f"\n{title}")
        for name in names:
            try:
                importlib.import_module(name)
                print(f"  ok       {name}", flush=True)
            except Exception as exc:  # report every failure instead of stopping at the first
                print(f"  PROBLEM  {name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
