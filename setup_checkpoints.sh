#!/usr/bin/env bash
# Uncomment the block for the pretrained you want to download (sup21k is enabled by default).
set -e
PY="${PYTHON:-python}"
CKPT="$(cd "$(dirname "$0")" && pwd)/checkpoints"
mkdir -p "$CKPT"

# sup21k
$PY -c "import timm,torch; torch.save(timm.create_model('vit_base_patch16_224_in21k',pretrained=True,num_classes=0).state_dict(),'$CKPT/sup21k.pth')"

# sup1k
# $PY -c "import timm,torch; torch.save(timm.create_model('vit_base_patch16_224',pretrained=True,num_classes=0).state_dict(),'$CKPT/sup1k.pth')"

# dino1k
# wget -q -O "$CKPT/dino_vitbase16_pretrain.pth" https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth

# ibot1k
# wget -q -O "$CKPT/ibot1k_raw.pth" https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot/vitb_16/checkpoint.pth
# $PY -c "import torch; t=torch.load('$CKPT/ibot1k_raw.pth',map_location='cpu')['teacher']; torch.save({'state_dict':{k.replace('backbone.',''):v for k,v in t.items()}},'$CKPT/ibot_1k.pth')"
# rm -f "$CKPT/ibot1k_raw.pth"

# ibot21k
# wget -q -O "$CKPT/checkpoint.pth" https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot/vitb_16_pt22k/checkpoint.pth

ls "$CKPT"
