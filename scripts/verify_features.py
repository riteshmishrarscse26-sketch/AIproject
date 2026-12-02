import os, sys, torch
bad = 0
for d in ("data/features/video", "data/features/audio"):
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if f.endswith(".part"):
            os.remove(p); bad += 1; continue
        try:
            torch.load(p, map_location="cpu")
        except Exception:
            os.remove(p); bad += 1
print(f"[verify] removed {bad} unreadable or partial feature files")
sys.exit(1 if bad else 0)
