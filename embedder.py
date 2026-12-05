import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier

_model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_ecapa",
    run_opts={"device": "cpu"},
)

def embed(wav):
    """16 kHz float32 numpy array -> L2-normalized 192-d vector"""
    with torch.no_grad():
        t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
        e = _model.encode_batch(t).squeeze().cpu().numpy()
    return e / np.linalg.norm(e)