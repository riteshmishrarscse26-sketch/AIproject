#!/usr/bin/env bash
cd "$HOME/Downloads/AI Project" && source .venv/bin/activate
while pgrep -f extract_features_streaming >/dev/null; do sleep 60; done
for i in 1 2 3 4; do
  python scripts/verify_features.py && break
  python scripts/extract_features_streaming.py --device cpu >> extract.log 2>&1
done
echo "features: $(ls data/features/video | wc -l) video, $(ls data/features/audio | wc -l) audio"
rm -f ckpts/multimodal_*_best.pth       # stale checkpoints from the old feature space
for s in 42 1337 2024; do for ft in concat cross_attention; do
  python train_multimodal.py --fusion_type $ft --epochs 15 --seed $s --device cpu
  python test_multimodal.py --fusion_type $ft --seed $s --device cpu \
      --checkpoint ckpts/multimodal_${ft}_seed${s}_best.pth
done; done
python fairness_eval.py --fusion_type concat cross_attention --seeds 42 1337 2024
