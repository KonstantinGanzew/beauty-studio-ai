"""Score all validation candidates in bounded batches across component boundaries."""
import numpy as np
import torch


def batched_scores(predict, manifest, data, chunk=384):
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("A positive integer batch size is required.")
    groups = [(i, g) for i, g in enumerate(manifest["groups"]) if g["split"] == "val"]
    if not groups:
        return {}, {}
    if any(g["count"] < 1 for _, g in groups):
        raise ValueError("Validation groups must be nonempty.")
    indices = np.concatenate([np.arange(g["start"], g["start"] + g["count"]) for _, g in groups])
    output = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), chunk):
        stop = min(start + chunk, len(indices))
        values = np.asarray(predict(data[indices[start:stop]]))
        if values.shape != (stop - start,) or not np.isfinite(values).all():
            raise ValueError("The scorer must return one finite logit per candidate.")
        output[start:stop] = values
    choices, scores, start = {}, {}, 0
    for i, group in groups:
        values = output[start:start + group["count"]]
        choices[i], scores[i] = int(values.argmax()), values.tolist()
        start += group["count"]
    return choices, scores


def choices_and_scores(model, manifest, data, device="cuda", chunk=384):
    model.eval()
    with torch.inference_mode():
        def predict(inputs):
            return model(torch.from_numpy(inputs).to(device=device, dtype=torch.float32) / 255).cpu().numpy()
        return batched_scores(predict, manifest, data, chunk)
