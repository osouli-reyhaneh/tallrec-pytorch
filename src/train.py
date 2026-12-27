import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from dataset import create_tallrec_samples, TALLRecDataset
from model import load_tallrec_model
from evaluate import evaluate_tallrec

def main():
    data_path = os.path.join("data", "u.data")
    item_path = os.path.join("data", "u.item")
    
    print("Loading samples and formatting prompts...")
    all_samples = create_tallrec_samples(data_path, item_path, max_history=5, max_samples=400)
    
    train_size = int(0.8 * len(all_samples))
    train_samples = all_samples[:train_size]
    test_samples = all_samples[train_size:]
    
    print(f"Total samples: {len(all_samples)} (Train: {len(train_samples)}, Test: {len(test_samples)})")
    
    device = "cpu"
    print("Initializing LLM with LoRA adaptation...")
    model, tokenizer = load_tallrec_model(model_name="distilgpt2", lora_r=8, lora_alpha=16)
    model.to(device)
    
    train_dataset = TALLRecDataset(train_samples, tokenizer, max_len=128)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    optimizer = AdamW(model.parameters(), lr=5e-4)
    epochs = 3
    
    print("\nStarting LoRA Fine-Tuning on CPU...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        acc, auc = evaluate_tallrec(model, tokenizer, test_samples, device=device)
        print(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {avg_loss:.4f} | Test Acc: {acc:.4f} | Test AUC: {auc:.4f}")
        
    os.makedirs("checkpoints", exist_ok=True)
    model.save_pretrained("checkpoints/tallrec_lora")
    tokenizer.save_pretrained("checkpoints/tallrec_lora")
    print("\nTraining completed! LoRA adapter weights saved to checkpoints/tallrec_lora")

if __name__ == "__main__":
    main()
