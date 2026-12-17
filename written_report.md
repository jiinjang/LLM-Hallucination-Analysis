# Analysis of Hallucination Patterns in Large Language Models

## 1. Motivation

Large language models are increasingly used to answer questions, summarize information, and support decisions. However, these systems can produce hallucinations: statements that sound plausible but are factually incorrect or unsupported by the available evidence. Because hallucinated answers can be fluent and detailed, users may not recognize the error and may make decisions based on inaccurate information.

Retrieval-augmented generation (RAG) is one approach that provides a language model with external information. Retrieval can give a model useful evidence, but retrieved information does not guarantee that the final answer is correct. Previous research has therefore created datasets and evaluation methods for studying hallucinations in language-model and RAG systems (Li et al., 2023; Niu et al., 2024; Friel et al., 2024).

The original project proposal planned to compare multiple RAG datasets. To keep the final project appropriate for the course timeline and to make the data analysis fully reproducible, the implemented project focuses on the QA portion of HaluEval. This narrower scope allows a direct comparison between a correct answer and a hallucinated answer for the same question.

## 2. Claim

Simple and interpretable text features, especially answer length and similarity to supporting knowledge, can reveal hallucination-related patterns and distinguish correct and hallucinated answers in the HaluEval QA dataset.

This claim is limited to the HaluEval QA data used in this project. It does not claim that the same features will perform equally well on all real-world language-model responses or all RAG systems.

## 3. Related Work

Li et al. (2023) introduced HaluEval, a large-scale benchmark for evaluating hallucinations in language models. Their work showed that language models can have difficulty recognizing hallucinations and that external knowledge and additional reasoning can help with detection. This project uses the HaluEval QA data, but focuses on simple exploratory features rather than developing a new hallucination-detection method.

Research on hallucination has also examined its causes, categories, and mitigation methods. Huang et al. (2025) reviewed hallucination taxonomies and approaches for detection and reduction. Perković et al. (2024) discussed why hallucinations occur and described possible ways to address them. These studies provide background for interpreting answer-level patterns, but they do not replace direct analysis of the dataset used here.

For retrieval-augmented systems, Niu et al. (2024) introduced RAGTruth, an annotated corpus for studying hallucinations in RAG responses. Friel et al. (2024) introduced RAGBench, an explainable benchmark for evaluating retrieval-augmented generation across tasks and domains. These datasets are relevant to the original proposal and could support a larger follow-up study. The current project is different because it analyzes HaluEval QA records with Pandas, visualizations, TF-IDF similarity, and a small logistic-regression model instead of comparing multiple RAG benchmarks.

## 4. Research Questions

This project addresses four questions:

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

The notebook loads the data with Pandas and checks its shape, column names, missing values, and duplicate questions. The dataset has 10,000 rows, four columns, no missing values, and no duplicate questions.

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

The average cosine similarity is **0.323** for correct answers and **0.357** for hallucinated answers. This is the opposite of the initial expectation that correct answers would always be more similar to the supporting knowledge.

One possible explanation is that the hallucinated answers are longer and repeat more words from the knowledge text. This finding is important because it shows that textual overlap is not the same as factual support. An answer can use words from the evidence and still contain an incorrect claim.

### Classification

The logistic regression model achieves **94.5% test accuracy** using only answer length and knowledge similarity. The confusion matrix shows 1,918 correctly classified correct answers, 82 correct answers classified as hallucinated, 138 hallucinated answers classified as correct, and 1,862 correctly classified hallucinated answers.

The result answers the fourth research question positively for this dataset. However, the accuracy should be interpreted cautiously. The large difference in average answer length probably makes the two classes easier to separate than they would be in a more realistic collection of responses. The result is evidence of separability in HaluEval, not proof of a general-purpose hallucination detector.

## 7. Future Work

The most important next step is to test whether these patterns appear outside HaluEval. The original proposal planned to analyze RAGTruth and RAGBench. A follow-up project could use those datasets to compare hallucination patterns across tasks and domains and to examine how retrieved evidence is used.

The classification experiment should also control for answer length. For example, future work could compare responses with similar lengths or evaluate a model after removing length-related features. This would show whether similarity and other features provide useful information beyond the easiest benchmark difference.

Additional limitations should also be considered. HaluEval provides a balanced pair structure that may not match the distribution of real user queries. The answer labels come from the benchmark rather than an independent fact-checking process. The word-frequency method is sensitive to punctuation and does not capture meaning. Finally, cosine similarity measures lexical overlap and may miss paraphrases or contradictions.

Future analyses could add semantic similarity, claim-level factual evaluation, better text preprocessing, confidence calibration, and evaluation on external datasets. These steps would help determine whether the observed patterns generalize to real RAG systems and different language-model tasks.

## 8. Bibliography

Friel, R., Belyi, M., & Sanyal, A. (2024). *RAGBench: Explainable benchmark for retrieval-augmented generation systems*. arXiv. https://arxiv.org/abs/2407.11005

Huang, L., et al. (2025). A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. *ACM Transactions on Information Systems, 43*(2), Article 42. https://doi.org/10.1145/3703155

Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). HaluEval: A large-scale hallucination evaluation benchmark for large language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 6449–6464. https://doi.org/10.18653/v1/2023.emnlp-main.397

Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 10862–10878. https://doi.org/10.18653/v1/2024.acl-long.585

Perković, G., Drobnjak, A., & Botički, I. (2024). Hallucinations in LLMs: Understanding and addressing challenges. *2024 47th MIPRO ICT and Electronics Convention*, 2084–2088. https://doi.org/10.1109/MIPRO60963.2024.10569238

