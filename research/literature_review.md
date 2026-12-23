# Literature Review — Software Task Difficulty Prediction (Top 2 Most Relevant Papers)

This focused literature review highlights the **2 research papers most directly aligned** with our project (**3-class ordered difficulty prediction `Easy / Medium / Hard` for competitive programming problems**) along with their **IEEE-format references** and local PDF copies in [`research/docs/`](docs/).

---

## Comparison Summary (Used on Canva Slide 12)

| Ref | Paper | Dataset & Task | Method & Features | Key Result | Key Limitation vs. Our Project |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **[1]** | **Tabib & Deedar (2025)** *(arXiv:2511.18597)* | `1,825` LeetCode problems (**Easy / Medium / Hard**) | **LightGBM** (TF-IDF + numeric constraints & acceptance rate) vs. **GPT-4o** | LightGBM **`86.0%` Acc (`83.7%` F1)** vs. GPT-4o `37.75%` Acc (`35.6%` F1) | Single platform; relies on **post-hoc acceptance rate** (unavailable for new tasks); no dense embeddings |
| **[2]** | **Wang, Zhang & Wang (2024)** *(arXiv:2406.08828 — C-BERT)* | `5,302` Codeforces (**3-class**) & `1,223` CodeChef (5-class), 5-fold CV | Coupled **BERT (text) + CodeBERT (C/C++ solution)** + operational limits | Full C-BERT `70.49%` Acc (`71.01%` F1) vs. **text-only BERT `54.19%` Acc (`53.07%` F1)** | Requires **reference solution code & tags** at inference; pure-text BERT underperforms |
| **Ours** | **Our Project (2026)** | **BAAI/TACO + multi-source** (`23,189` train / `2,494` test, **3-class**) | **Word+Char TF-IDF + 40 constraint features + 3 Head+Tail dense encoders + Frank & Hall ordinal ensembles** | **5-Fold CV `0.6940` Macro F1 (`0.7201` QWK, `1.80%` ±2 err)**; Test **`0.6687` F1 (`1.24%` ±2 err)** | **Strictly pre-submission & text-only**, multi-platform, shortcut-audited, real-time web app |

---

## Local PDFs (Ready to Read Offline)

1. **[1] Tabib & Deedar (2025):** [`research/docs/Tabib_Deedar_2025_LLM_vs_LightGBM_Difficulty.pdf`](docs/Tabib_Deedar_2025_LLM_vs_LightGBM_Difficulty.pdf)
2. **[2] Wang, Zhang & Wang (2024):** [`research/docs/Wang_et_al_2024_CBERT_Programming_Difficulty.pdf`](docs/Wang_et_al_2024_CBERT_Programming_Difficulty.pdf)

---

## References (IEEE Format — Used on Canva Slide 22)

[1] H. M. S. Tabib and J. A. Deedar, "Toward Trustworthy Difficulty Assessments: Large Language Models as Judges in Programming and Synthetic Tasks," *arXiv preprint arXiv:2511.18597*, Nov. 2025. [Online]. Available: https://arxiv.org/pdf/2511.18597.pdf

[2] Z. Wang, W. Zhang, and J. Wang, "Estimating Difficulty Levels of Programming Problems with Pre-trained Models," *arXiv preprint arXiv:2406.08828*, Jun. 2024. [Online]. Available: https://arxiv.org/pdf/2406.08828.pdf
