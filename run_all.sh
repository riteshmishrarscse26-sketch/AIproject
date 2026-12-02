#!/usr/bin/env bash
set -e
AVAIL=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
echo "Free space: ${AVAIL} GB"
if [ "${AVAIL:-0}" -lt 5 ]; then echo "Less than 5 GB free: clean up first"; exit 1; fi

wc -l data/multimodal_dataset/splits/*.csv
find data/FakeAVCeleb -name "*.mp4" | wc -l

python scripts/prepare_fakeavceleb.py --root_dir data/FakeAVCeleb
python scripts/extract_video.py --input_dir data/FakeAVCeleb
python scripts/extract_audio.py --input_dir data/FakeAVCeleb
python scripts/extract_video_features.py --device cuda
python scripts/extract_audio_features.py --device cuda
rm -rf data/processed

for s in 42 1337 2024; do for ft in concat cross_attention; do
  python train_multimodal.py --fusion_type $ft --epochs 15 --seed $s --device cuda
  python test_multimodal.py --fusion_type $ft --seed $s --device cuda \
      --checkpoint ckpts/multimodal_${ft}_seed${s}_best.pth
done; done

python fairness_eval.py --fusion_type concat cross_attention --seeds 42 1337 2024
