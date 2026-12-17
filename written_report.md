# Analysis of Hallucination Patterns in Large Language Models

## 1. Motivation

People now use large language models to answer questions and summarize information. These systems can also produce hallucinations: statements that sound plausible but are incorrect or unsupported. A confident answer can therefore be misleading even when it is written clearly.

Retrieval-augmented generation (RAG) gives a model external information before it answers. That information can help, but it does not guarantee that the final response is correct. Researchers have created datasets for studying this problem in language-model and RAG settings (Li et al., 2023; Niu et al., 2024; Friel et al., 2024).

My proposal planned to compare multiple RAG datasets. During implementation, I narrowed the project to the QA portion of HaluEval. This gave me one dataset that I could inspect carefully and a direct pairwise comparison for each question.

## 2. Claim

Answer length and similarity to the supporting knowledge can reveal useful differences between correct and hallucinated answers in the HaluEval QA dataset. I test this claim with descriptive statistics and a small logistic-regression model.

The claim applies only to this benchmark. It does not mean that the same features will work equally well for other models, tasks, or real-world RAG responses.

## 3. Related Work

Li et al. (2023) introduced HaluEval, a benchmark for evaluating hallucinations in language models. They found that models can have difficulty recognizing hallucinations and that external knowledge can help with detection. I use the QA portion of HaluEval, but my goal is exploratory analysis rather than a new detection method.

Huang et al. (2025) reviewed hallucination categories, causes, and detection methods. Perković et al. (2024) discussed why hallucinations occur and how researchers might reduce them. I use these papers to frame the analysis, while the measurements in this report come from the HaluEval file.

For retrieval-augmented systems, Niu et al. (2024) introduced RAGTruth, an annotated corpus of RAG responses. Friel et al. (2024) introduced RAGBench, which evaluates RAG across tasks and domains. I did not analyze either dataset in the final implementation. They remain useful options for a follow-up study. My implementation instead uses Pandas, Matplotlib, TF-IDF similarity, and logistic regression on HaluEval QA records.

## 4. Research Questions

I asked four questions:

1. Do correct and hallucinated answers differ in length?
2. Are certain words or expressions more common in hallucinated answers?
3. How similar are correct and hallucinated answers to the provided knowledge?
4. Can answer length and text similarity be used to distinguish the two answer types?

## 5. Solution Approach

### Dataset

The analysis uses `data/qa_data.json` from the QA portion of HaluEval. The file contains 10,000 question records and four fields:

- `knowledge`: supporting text
- `question`: the question
- `right_answer`: the correct answer
- `hallucinated_answer`: the hallucinated answer

Although the file uses the `.json` extension, it is stored as JSON Lines, with one JSON object on each line. Each record contains one answer of each type. Therefore, the dataset is balanced by construction, with 10,000 correct answers and 10,000 hallucinated answers after the two answer columns are compared. This balance is not interpreted as a real-world hallucination rate.

### Data inspection and assumptions

The notebook loads the file with Pandas and checks its shape, column names, missing values, and duplicate questions. It reports 10,000 rows and four columns. Every column has zero missing values, and the question column has zero duplicates.

The project treats `right_answer` as the correct reference answer and `hallucinated_answer` as the hallucinated response because these labels are provided by HaluEval. The project does not independently fact-check every answer. This assumption is appropriate for an introductory dataset-analysis project because the benchmark already provides the labels, but it means that the results depend on HaluEval's construction and annotation process.

### Answer length

For each answer, the notebook splits the text on spaces and counts the resulting words. It calculates the mean and summary statistics and creates a boxplot to compare the distributions of correct and hallucinated answer lengths.

### Word frequency

The notebook converts answers to lowercase, splits them into words, removes a basic list of common stop words, and uses Pandas `value_counts()` to find the 15 most frequent words for each answer type. This is a simple and interpretable method. It does not perform advanced linguistic processing, so punctuation and some common words may remain.

### TF-IDF and cosine similarity

The notebook combines the knowledge, correct answers, and hallucinated answers into one text collection. `TfidfVectorizer` converts the text into numerical vectors. The vectors are then separated into knowledge vectors and the two types of answer vectors. Paired cosine distance is converted into cosine similarity with:

```text
similarity = 1 - cosine distance
```

The resulting score measures word-level overlap between each answer and its paired knowledge. It does not directly verify whether a claim is logically or factually correct.

### Classification model and evaluation

The optional classification experiment uses two features: answer length and similarity to knowledge. A logistic regression model predicts whether an answer is correct or hallucinated.

To avoid leakage from paired records, the notebook first splits the question indices into training and test groups. Eighty percent of the questions are used for training and twenty percent for testing. Both answers associated with a question remain in the same group. The final test set contains 4,000 answers: 2,000 correct and 2,000 hallucinated.

## 6. Solution and Results

### Answer length

The average correct answer length is **2.2247 words**, or approximately **2.22 words**. The average hallucinated answer length is **10.9865 words**, or approximately **10.99 words**. Hallucinated answers are therefore almost five times longer on average in this dataset.

This result supports the first research question. It also suggests that answer length is a strong benchmark pattern. However, length alone cannot establish that an individual answer is hallucinated.

### Word frequency

The most frequent words differ between the two answer types. Correct answers include frequent short responses such as `yes` and `no`, along with terms such as `american`, `new`, and `university`. Hallucinated answers include terms such as `not`, `both`, `born`, `film`, and `played`.

These patterns are descriptive rather than causal. The longer average length of hallucinated answers may give them more opportunities to contain content-related words. The word-frequency analysis therefore helps identify differences in response style, but it does not independently measure truthfulness.

### Similarity to knowledge

The average cosine similarity is **0.323** for correct answers and **0.357** for hallucinated answers. This is opposite to my initial expectation that correct answers would be more similar to the supporting knowledge.

The longer hallucinated answers may have more chances to repeat words from the knowledge text. In other words, textual overlap is not the same as factual support. An answer can reuse words from the evidence and still make an incorrect claim.

### Classification

The logistic regression model achieves **94.5% test accuracy** using only answer length and knowledge similarity. The confusion matrix shows 1,918 correctly classified correct answers, 82 correct answers classified as hallucinated, 138 hallucinated answers classified as correct, and 1,862 correctly classified hallucinated answers.

For this dataset, the result supports the fourth research question. The accuracy still needs caution. The large length difference probably makes the classes easier to separate than they would be in a more realistic collection of responses. The result shows separability in HaluEval, not a general-purpose hallucination detector.

## 7. Future Work

The first next step is to test whether these patterns appear outside HaluEval. My proposal named RAGTruth and RAGBench, so a follow-up project could use those datasets to compare tasks and examine how responses use retrieved evidence.

The classification experiment should also control for answer length. For example, future work could compare responses with similar lengths or evaluate a model after removing length-related features. This would show whether similarity and other features provide useful information beyond the easiest benchmark difference.

There are several other limitations. HaluEval's balanced pairs may not match real user queries. The labels come from the benchmark rather than from a new fact-checking process. The word-frequency code is sensitive to punctuation and does not capture meaning. Cosine similarity can also miss paraphrases and contradictions.

Future analyses could add semantic similarity, claim-level factual checks, and better preprocessing. Testing on external datasets would show whether the patterns generalize to RAG systems and other language-model tasks.

## 8. Bibliography

Friel, R., Belyi, M., & Sanyal, A. (2024). *RAGBench: Explainable benchmark for retrieval-augmented generation systems*. arXiv. https://arxiv.org/abs/2407.11005

Huang, L., et al. (2025). A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. *ACM Transactions on Information Systems, 43*(2), Article 42. https://doi.org/10.1145/3703155

Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). HaluEval: A large-scale hallucination evaluation benchmark for large language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 6449–6464. https://doi.org/10.18653/v1/2023.emnlp-main.397

Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 10862–10878. https://doi.org/10.18653/v1/2024.acl-long.585

Perković, G., Drobnjak, A., & Botički, I. (2024). Hallucinations in LLMs: Understanding and addressing challenges. *2024 47th MIPRO ICT and Electronics Convention*, 2084–2088. https://doi.org/10.1109/MIPRO60963.2024.10569238

