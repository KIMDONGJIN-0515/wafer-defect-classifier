import numpy as np
import torch
from wafer import CLASSES
from wafer.data import load_dataset
from wafer.model import build_model, prepare_inputs


if __name__ == "__main__":
    _, _, (X_test, y_test) = load_dataset()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_labels=len(CLASSES), pretrained=True).to(device)
    model.eval()

    inputs = prepare_inputs(X_test).to(device)
    preds = []
    batch_size = 64

    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size]
            logits = model(pixel_values=batch).logits
            preds.append(torch.argmax(logits, dim=-1).cpu().numpy())

    y_pred = np.concatenate(preds, axis=0)
    evaluate_predictions(y_test, y_pred)