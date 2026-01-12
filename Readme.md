# Anchor-Cap Balancing with Hierarchical KNN-MLP Ensemble for Arabic Medical Multiclass Classification

**Title:** A Comprehensive Study of Arabic Medical Text Classification: Fine-Tuning, Hierarchical Models for Extreme Imbalance in EACL 2026 AbjadNLP Shared Task 4
**Authors:** Ahmed Megahed  
**Affiliation:** Independent Researcher, Qalyubia, Egypt  
**Contact:** ahmed.megahed@fci.bu.edu.eg

## Abstract

The EACL 2026 AbjadNLP Shared Task 4 presents a challenging multi-class classification problem in Arabic medical text, featuring 82 categories with severe class imbalance. This paper introduces a single-model approach based on fine-tuned Asafaya embedding combined with Hierarchical classical classifiers, achieving a competitive macro F1 score of 0.46 on the leaderboard. We explore various modeling strategies, including tree-based ensembles, LLM baselines, and hierarchical correction for rare classes, highlighting the effectiveness of domain-specific fine-tuning in low-resource settings. Our results demonstrate that a single fine-tuned Arabic BERT variant can serve as a strong baseline in extreme imbalance scenarios, outperforming more complex ensembles in simplicity and reproducibility. This work provides valuable insights for advancing Arabic medical NLP and underscores the need for specialized resources in underrepresented domains.

**Keywords:** Arabic NLP, Medical Text Classification, Class Imbalance, Hierarchical Models, Asafaya BERT, AbjadNLP Shared Task

## 1. Introduction

Arabic medical NLP remains under-resourced despite the growing need for automated tools in healthcare across Arabic-speaking regions. The EACL 2026 AbjadNLP Shared Task 4 focuses on multi-class classification of Arabic medical texts into 82 fine-grained categories, characterized by extreme class imbalance (many rare classes with very few samples).

Initial experiments with standard fine-tuned models and ensembles yielded macro F1 scores around 0.30–0.38, indicating that model architecture alone was insufficient. The core limitation was the dataset's severe imbalance and limited size for rare classes.

To address this, we shifted focus to **data-centric improvements** via selective augmentation from an external Arabic healthcare dataset, combined with **anchor-cap balancing** (capping dominant classes at 600 samples) and a **hierarchical classification pipeline**. Our best approach—fine-tuned Asafaya embeddings + KNN as base classifier + MLP for rare-class correction—achieved **macro F1 = 0.46**, ranking competitively on the leaderboard.

This paper details our iterative experimentation, data augmentation strategy, and the proposed hierarchical model, offering lessons for low-resource, highly imbalanced multiclass tasks in domain-specific Arabic NLP.

## 2. Related Work

Arabic BERT variants (e.g., AraBERT, MARBERT, CAMeL-BERT, Asafaya) have been successfully fine-tuned for various downstream tasks, including sentiment analysis and NER. In medical domains, domain-adapted models show promise, but extreme imbalance (82 classes, many with <50 samples) poses unique challenges.

Hierarchical classification has been effective for imbalanced multiclass problems by separating rare vs. common classes. Oversampling techniques like SMOTE variants (e.g., DEEPSMOTE) and retrieval-augmented methods were explored but underperformed compared to targeted augmentation.

External resources like Arabic healthcare QA datasets enable selective augmentation for underrepresented classes.

## 3. Dataset and Preprocessing

### 3.1 Original Task Dataset

The AbjadNLP Shared Task 4 dataset consists of Arabic medical question-answer pairs or texts labeled into 82 classes. It exhibits **severe class imbalance**, with dominant classes having hundreds of samples and rare ones fewer than 50 (or even single digits).

### 3.2 Data Augmentation and Balancing

After confirming that model improvements alone saturated around 0.38 macro F1, we augmented using the external [Arabic Healthcare dataset](https://www.kaggle.com/datasets/mohamedramadan2040/arabic-healthcare) (Arabic medical Q&A pairs from reliable sources).

- **Anchor-Cap Balancing**: Capped samples per class at 600 in the original dataset to prevent dominance by frequent classes.
- **Selective Augmentation**: Only underrepresented/rare classes (< threshold, e.g., 100–200 samples) received additional samples from the external dataset, preserving semantic relevance.
- **Preprocessing**: Standard Arabic text cleaning (normalization, removal of diacritics if needed, tokenization using Asafaya tokenizer).

This balanced approach significantly boosted performance for tail classes without diluting head-class quality.

## 4. Experiments and Baselines

We evaluated a wide range of approaches on the development set (macro F1):

| Rank | Model / Approach                                      | Macro F1 Score |
|------|-------------------------------------------------------|----------------|
| 1    | **Improved data + hierarchical KNN + MLP** (Best)    | **0.46**       |
| 2    | KNN + hierarchical MLP with Asafaya embeddings        | 0.3849         |
| 3    | Fine-tuned Asafaya (8 epochs)                         | 0.38           |
| 4    | Retrieval-Augmented Classification (RAC)              | 0.3785         |
| 5    | 8-epoch Asafaya embeddings + KNN                      | 0.3775         |
| 6    | 8-epoch Asafaya embeddings + MLP                      | 0.37           |
| 7    | Asafaya embeddings + DEEPSMOTE + MLP                  | 0.3665         |
| 8    | Twitter-adapted LLM                                   | 0.3660         |
| 9    | AraBERT-large embeddings + MLP                        | 0.3505         |
| 10   | Basic Asafaya                                         | 0.35           |
| 19   | AraBERT-large + LinearSVM                             | 0.29           |

Key observation: Pure model upgrades yielded marginal gains; **data quality and balancing** were the bottleneck.

## 5. Proposed Model: Hierarchical KNN-MLP with Fine-tuned Asafaya

### 5.1 Fine-Tuning Asafaya

- Base model: `asafaya/bert-base-arabic` (pretrained on diverse Arabic corpus including dialects).
- Fine-tuning: 8 epochs on the balanced/augmented dataset.
- Hyperparameters: Learning rate 2e-5–5e-5, AdamW, batch size 16–32, early stopping.
- Output: Generate **normalized embeddings** (CLS token or mean pooling) using cosine similarity.

### 5.2 Hierarchical Classification Pipeline

1. **Base Classifier (KNN)**:
   - n_neighbors=25
   - weights='distance'
   - metric='cosine'
   - Fit on all training embeddings

2. **Rare Classes Specialist (MLP)**:
   - Identify rare labels (<50 samples).
   - Pipeline: StandardScaler → MLPClassifier (hidden layers: 1024-512-256-128, early_stopping=True, adaptive learning rate).
   - Trained only on rare subset for specialization.

3. **Inference with Hierarchical Correction**:
   - First prediction via KNN.
   - If predicted class is rare → re-query MLP specialist for correction.
   - Final label = MLP output if correction triggered, else KNN.

This hybrid leverages KNN's non-parametric strength for common classes and MLP's capacity for nuanced rare-class boundaries.

## 6. Results and Discussion

Our best model achieved **macro F1 = 0.46** on the dev set (and competitive leaderboard score). The hierarchical correction notably improved recall on tail classes without harming precision on head classes.

Ablations confirmed:
- Augmentation + capping → +0.07–0.08 F1 gain.
- Hierarchical MLP → additional +0.02–0.04 on rare classes.

Limitations: Reliance on external data quality; potential domain shift if augmentation sources differ slightly.

## 7. Conclusion

In extreme imbalance scenarios like AbjadNLP Shared Task 4, data-centric methods (selective augmentation, anchor-cap balancing) combined with lightweight hierarchical ensembles outperform complex LLM/ensemble stacks. Fine-tuned Asafaya with KNN-MLP correction offers a simple, reproducible, high-performing baseline for Arabic medical multiclass classification. Future work includes exploring task-specific continued pretraining and synthetic generation for rare classes.

## Acknowledgments

We thank the AbjadNLP 2026 organizers for this challenging task and the community for open Arabic resources.

## References

- Asafaya BERT: https://huggingface.co/asafaya/bert-base-arabic
- AbjadNLP 2026 Workshop: https://wp.lancs.ac.uk/abjad/
- Shared Task Page: https://balajinaga.github.io/EACL2026-Abjad-NLP-SharedTask/
- Augmentation Dataset: https://www.kaggle.com/datasets/mohamedramadan2040/arabic-healthcare

