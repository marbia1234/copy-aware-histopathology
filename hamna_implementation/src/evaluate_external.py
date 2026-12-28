import argparse
import torch
from torch.utils.data import DataLoader
from .common import CLASSES, get_device
from .data import HistologyDataset, read_manifest
from .model import build_resnet18
from .metrics import calculate_metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = get_device()
    frame = read_manifest(args.manifest)
    loader = DataLoader(HistologyDataset(frame), batch_size=args.batch_size, shuffle=False)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = build_resnet18(pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    yt, yp = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu().tolist()
            yt.extend(y.tolist())
            yp.extend(pred)
    print(calculate_metrics(yt, yp, CLASSES))

if __name__ == "__main__":
    main()
