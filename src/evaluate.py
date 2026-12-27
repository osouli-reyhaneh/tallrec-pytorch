import torch
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

def evaluate_tallrec(model, tokenizer, test_samples, device="cpu"):
    model.eval()
    
    yes_token_id = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_token_id = tokenizer.encode(" No", add_special_tokens=False)[0]
    
    y_true = []
    y_scores = []
    y_preds = []
    
    with torch.no_grad():
        for sample in test_samples:
            prompt = f"{sample['instruction']} Answer:"
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            outputs = model(**inputs)
            logits = outputs.logits[0, -1, :]
            
            yes_score = logits[yes_token_id].item()
            no_score = logits[no_token_id].item()
            
            prob_yes = np.exp(yes_score) / (np.exp(yes_score) + np.exp(no_score))
            pred = "Yes" if prob_yes >= 0.5 else "No"
            
            y_true.append(1 if sample['label'] == "Yes" else 0)
            y_scores.append(prob_yes)
            y_preds.append(1 if pred == "Yes" else 0)
            
    acc = accuracy_score(y_true, y_preds)
    try:
        auc = roc_auc_score(y_true, y_scores)
    except Exception:
        auc = 0.5
        
    return acc, auc
