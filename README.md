# TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Models for Recommendation

A PyTorch implementation of the **TALLRec** framework (RecSys 2023) for aligning Large Language Models (LLMs) with recommendation tasks using Low-Rank Adaptation (LoRA), evaluated on the MovieLens 100K dataset.

Developed as part of doctoral research in Explainable and Agentic Recommender Systems.

---

## 1. Overview & Architecture

Large Language Models (LLMs) possess vast world knowledge and strong generalization capabilities but lack task-specific domain alignment when applied directly to collaborative recommendation tasks. **TALLRec** formulates the recommendation problem into an instruction-following sequence classification task:

1. **Instruction Formulation**: User interaction history and target candidate items are converted into natural language instructions:
   > *"User has watched and rated the following movies: [Movie 1], [Movie 2], ... Will the user like the movie '[Candidate]'? Answer Yes or No."*
2. **Parameter-Efficient Fine-Tuning (PEFT)**: Instead of fine-tuning the entire backbone, TALLRec applies **LoRA (Low-Rank Adaptation)** to query/key/value projection matrices ($W_0 + \Delta W = W_0 + B \cdot A$), reducing trainable parameters to less than **0.2%** of total weights.
3. **Binary Probability Scoring**: The likelihood of generating token `" Yes"` versus `" No"` is normalized to generate recommendation confidence scores for CTR/ranking prediction.

---

## 2. Experimental Setup & Results

- **Dataset**: MovieLens 100K (`u.data` ratings + `u.item` movie metadata)
- **Base LLM Backbone**: DistilGPT-2 (Causal LM, 82.06M total parameters)
- **LoRA Configuration**: r = 8, alpha = 16, Dropout = 0.05, Target Modules: c_attn
- **Trainable Parameters**: 147,456 (0.1797% of total parameters)
- **Training Epochs**: 3 epochs on CPU (Batch Size = 8, AdamW, Learning Rate = 5e-4)

### Training & Evaluation Log

| Epoch | Training Loss | Test Accuracy | Test AUC |
| :---: | :-----------: | :-----------: | :------: |
| 01    | 3.8295        | 0.5500        | 0.3583   |
| 02    | 1.7771        | 0.5375        | 0.3941   |
| 03    | 1.3331        | 0.4875        | 0.4085   |

---

## 3. Repository Structure

tallrec-pytorch/
├── data/                    # Dataset directory (MovieLens 100K)
├── checkpoints/             # Saved LoRA adapter weights and tokenizer
├── src/
│   ├── __init__.py
│   ├── dataset.py           # Movie title mapping and prompt construction
│   ├── model.py             # LLM initialization with LoRA PEFT adapter
│   ├── evaluate.py          # Logit-based binary scoring (AUC & Accuracy)
│   └── train.py             # End-to-end instruction tuning script
├── .gitignore
├── requirements.txt
└── README.md

---

## 4. Quickstart

### Environment Setup

git clone https://github.com/osouli-reyhaneh/tallrec-pytorch.git
cd tallrec-pytorch
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

### Dataset Preparation

Place `u.data` and `u.item` from the MovieLens 100K benchmark into the `data/` directory:

data/
├── u.data
└── u.item

### Training & Evaluation

python src/train.py

---

## 5. References

@inproceedings{bao2023tallrec,
  author    = {Keqin Bao and Jizhi Zhang and Yang Zhang and Wenjie Wang and Fuli Feng and Xiangnan He},
  title     = {TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Models for Recommendation},
  booktitle = {Proceedings of the 17th ACM Conference on Recommender Systems (RecSys '23)},
  pages     = {1007--1014},
  year      = {2023},
  doi       = {10.1145/3604915.3608857}
}

---

## Author

- Reyhaneh Osouli – PhD Student in Software Engineering
- Research Focus: Explainable Recommender Systems (XRS), Sequential Modeling, and LLM-based RecSys
