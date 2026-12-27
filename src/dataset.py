import pandas as pd
import torch
from torch.utils.data import Dataset

def load_movie_titles(item_path):
    titles = {}
    with open(item_path, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('|')
            if len(parts) >= 2:
                movie_id = int(parts[0])
                title = parts[1]
                titles[movie_id] = title
    return titles

def create_tallrec_samples(data_path, item_path, max_history=5, max_samples=1000):
    titles = load_movie_titles(item_path)
    df = pd.read_csv(data_path, sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
    df = df.sort_values(by=['user_id', 'timestamp'])
    
    samples = []
    grouped = df.groupby('user_id')
    
    for user_id, group in grouped:
        items = group['item_id'].tolist()
        ratings = group['rating'].tolist()
        
        if len(items) < 3:
            continue
            
        history_titles = [titles.get(i, f"Movie {i}") for i in items[:-1][-max_history:]]
        target_item = items[-1]
        target_title = titles.get(target_item, f"Movie {target_item}")
        label = "Yes" if ratings[-1] >= 4 else "No"
        
        instruction = (
            f"User has watched and rated the following movies: {', '.join(history_titles)}. "
            f"Will the user like the movie '{target_title}'? Answer Yes or No."
        )
        samples.append({"instruction": instruction, "label": label})
        
        if len(samples) >= max_samples:
            break
            
    return samples

class TALLRecDataset(Dataset):
    def __init__(self, samples, tokenizer, max_len=128):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        item = self.samples[idx]
        full_text = f"{item['instruction']} Answer: {item['label']}"
        inputs = self.tokenizer(
            full_text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        input_ids = inputs["input_ids"].squeeze(0)
        attention_mask = inputs["attention_mask"].squeeze(0)
        labels = input_ids.clone()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
