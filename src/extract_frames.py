"""
Extract 1 fps frames from FF++ raw videos into data/real/ and data/fake/.
Collision-safe naming: real__<id>__f<N>.jpg / fake__<method>__<pair>__f<N>.jpg
Methods used: Deepfakes + FaceSwap (DeepFakeDetection skipped -- actor IDs missing).
Actual output: ~141 real, ~279 fake frames (15 frame cap per video).
Run with --clean to wipe data/real and data/fake before extracting.
"""

import subprocess, pathlib, argparse, shutil

REAL_SRC = pathlib.Path("data/raw/ffpp/original_sequences/youtube/c40/videos")
FAKE_METHODS = ["Deepfakes", "FaceSwap"]
FAKE_BASE = pathlib.Path("data/raw/ffpp/manipulated_sequences")
OUT_REAL = pathlib.Path("data/real")
OUT_FAKE = pathlib.Path("data/fake")
FPS = 1
MAX_FRAMES = 15

def extract(src: pathlib.Path, out_dir: pathlib.Path, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-i", str(src),
        "-vf", f"fps={FPS},select='lt(n\\,{MAX_FRAMES})'",
        "-vsync", "vfr",
        "-q:v", "2",
        str(out_dir / f"{prefix}__f%04d.jpg"),
        "-loglevel", "error", "-y"
    ]
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true",
                        help="Delete data/real and data/fake before extracting")
    args = parser.parse_args()

    if args.clean:
        for d in [OUT_REAL, OUT_FAKE]:
            if d.exists():
                shutil.rmtree(d)
                print(f"Cleared {d}")

    for vid in sorted(REAL_SRC.glob("*.mp4")):
        print(f"  real  {vid.name}")
        extract(vid, OUT_REAL, f"real__{vid.stem}")

    for method in FAKE_METHODS:
        method_dir = FAKE_BASE / method / "c40" / "videos"
        for vid in sorted(method_dir.glob("*.mp4")):
            print(f"  fake  {method}/{vid.name}")
            extract(vid, OUT_FAKE, f"fake__{method}__{vid.stem}")

    real_n = len(list(OUT_REAL.glob("*.jpg")))
    fake_n = len(list(OUT_FAKE.glob("*.jpg")))
    print(f"\nDone. real={real_n}  fake={fake_n}")
