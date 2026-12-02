"""Low-disk feature extraction: video file -> NSG features, nothing big written to disk.

The normal pipeline (extract_video.py -> extract_video_features.py) stores 16 float32 frames
of 224x224 for every clip: ~9.2 MB per video, i.e. ~190 GB for 20,341 videos. This script does
the same computation clip by clip in memory and saves only the small feature files:

    data/features/video/<sample_id>.pt     (16 x 256 floats)
    data/features/audio/<sample_id>.pt

* Same sample_id naming, same models and same preprocessing as the original scripts.
* Resumable: clips whose two feature files exist are skipped, so you can stop and rerun.
* Audio is demuxed to a temp file in RAM (/dev/shm) and deleted straight away.
* Feature files are written atomically (.part -> rename), so a full disk never leaves a
  half-written .pt that would later crash the dataset loader.
* The two extractors have no pretrained weights in this repo, so they start from random
  initialisation. To keep every run (and every resume) in the SAME feature space, the weights
  are created once with a fixed seed and saved to ckpts/feature_extractors.pt, then reloaded.

Run from the project root:
    python scripts/extract_features_streaming.py --device cuda
    python scripts/extract_features_streaming.py --categories RealVideo-RealAudio --device cuda
"""
import argparse
import errno
import os
import sys
import tempfile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from scripts.extract_video import extract_frames_from_video
from scripts.extract_audio import extract_audio_from_video
from scripts.extract_video_features import VideoNSGFeatureExtractor
from data.audio_dataset.audio_preprocess import AudioPreprocessor
from models.audio.audio_encoder import AudioNSGEncoder

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def save_atomic(tensor, path):
    tmp = path + ".part"
    torch.save(tensor, tmp)
    os.replace(tmp, path)


def build_models(args, device):
    ckpt = args.extractor_ckpt
    torch.manual_seed(args.seed)
    vext = VideoNSGFeatureExtractor(feature_dim=args.feature_dim)
    aenc = AudioNSGEncoder(feature_dim=args.feature_dim, score_checkpoint=None)
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location="cpu")
        vext.load_state_dict(state["video"])
        aenc.load_state_dict(state["audio"])
        print(f"[Stream] Loaded extractor weights from {ckpt} (keeps all runs in one feature space)")
    else:
        os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
        torch.save({"video": vext.state_dict(), "audio": aenc.state_dict(), "seed": args.seed}, ckpt)
        print(f"[Stream] Created extractor weights (seed {args.seed}) and saved them to {ckpt}")
    return vext.to(device).eval(), aenc.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="data/FakeAVCeleb")
    p.add_argument("--video_out", default="data/features/video")
    p.add_argument("--audio_out", default="data/features/audio")
    p.add_argument("--categories", nargs="*", default=None,
                   help="only these top-level folders, e.g. RealVideo-RealAudio FakeVideo-FakeAudio")
    p.add_argument("--max_videos", type=int, default=None)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--frame_size", type=int, default=224)
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--feature_dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--extractor_ckpt", default="ckpts/feature_extractors.pt")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.video_out, exist_ok=True)
    os.makedirs(args.audio_out, exist_ok=True)

    videos = []
    for root, _, files in os.walk(args.input_dir):
        for f in files:
            if f.lower().endswith(VIDEO_EXT):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, args.input_dir)
                if args.categories and rel.split(os.sep)[0] not in args.categories:
                    continue
                videos.append((full, os.path.splitext(rel.replace(os.sep, "_"))[0]))
    videos.sort(key=lambda t: t[1])
    if args.max_videos:
        videos = videos[: args.max_videos]
    if not videos:
        raise FileNotFoundError(f"No videos found in {args.input_dir} (categories={args.categories})")

    vext, aenc = build_models(args, device)
    pre = AudioPreprocessor(sample_rate=args.sample_rate)
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else None

    done = skipped = failed = 0
    for path, sid in tqdm(videos, desc="Streaming feature extraction"):
        v_out = os.path.join(args.video_out, f"{sid}.pt")
        a_out = os.path.join(args.audio_out, f"{sid}.pt")
        if os.path.exists(v_out) and os.path.exists(a_out):
            skipped += 1
            continue
        wav = None
        try:
            frames = extract_frames_from_video(path, args.num_frames, args.frame_size).to(device)
            with torch.no_grad():
                v_feat = vext(frames).cpu()
            fd, wav = tempfile.mkstemp(suffix=".wav", dir=shm)
            os.close(fd)
            extract_audio_from_video(path, wav, target_sample_rate=args.sample_rate)
            mel = pre.process_file(wav).unsqueeze(0).to(device)
            with torch.no_grad():
                a_feat, _ = aenc(mel)
            save_atomic(v_feat, v_out)               # video first, audio second: the clip only
            save_atomic(a_feat.squeeze(0).cpu(), a_out)   # counts as done when both exist
            done += 1
        except OSError as e:
            if e.errno == errno.ENOSPC:
                print("\n[Stream] DISK FULL. Free some space and rerun the same command: it resumes.")
                break
            failed += 1
            print(f"[Stream] skip {path}: {e}")
        except Exception as e:
            failed += 1
            print(f"[Stream] skip {path}: {e}")
        finally:
            if wav and os.path.exists(wav):
                os.remove(wav)

    print(f"[Stream] new: {done}, already done: {skipped}, failed: {failed}, total listed: {len(videos)}")


if __name__ == "__main__":
    main()
