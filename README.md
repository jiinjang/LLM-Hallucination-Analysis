# LLM Hallucination Analysis

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)

This project analyzes differences between correct and hallucinated answers using the QA portion of the HaluEval dataset.

It compares answer length, frequently used words, and similarity to the provided knowledge. It also examines whether these features can be used to distinguish hallucinated answers from correct answers.

This project was created as the final project for CPSC 507 Computer Programming.

---

## Main Features

- Inspect the structure of the HaluEval QA dataset
- Compare the lengths of correct and hallucinated answers
- Analyze frequently used words in each answer type
- Convert text into numerical features using TF-IDF
- Compare answers with the provided knowledge using cosine similarity
- Classify hallucinated answers using logistic regression
- Visualize the analysis results using Matplotlib

> **Note:** The HaluEval QA dataset contains one correct answer and one hallucinated answer for each question. Therefore, its 50/50 class ratio should not be interpreted as the hallucination rate of real large language models.

---

## Research Questions

1. Is there a difference in length between correct and hallucinated answers?
2. Are certain words or expressions more common in hallucinated answers?
3. How similar are correct and hallucinated answers to the provided knowledge?
4. Can answer length and text similarity be used to distinguish hallucinated answers?

---

## Dataset

This project uses the QA dataset from [HaluEval](https://github.com/RUCAIBox/HaluEval).

The dataset contains 10,000 questions. Each record includes:

- `knowledge`: supporting text for the question
- `question`: the question
- `right_answer`: the correct answer
- `hallucinated_answer`: the hallucinated answer

Although the data file uses the `.json` extension, it is stored in JSON Lines format, with one JSON object on each line.

### Data Preparation

The `data/qa_data.json` file used in the analysis is included in this repository.

If the data file is missing, it can be downloaded manually:

1. Go to the [HaluEval data directory](https://github.com/RUCAIBox/HaluEval/tree/main/data).
2. Select and download `qa_data.json`.
3. Create a `data` directory inside the project if it does not already exist.
4. Save the downloaded file as `data/qa_data.json`.

---

## Tools

- Python
- Jupyter Notebook
- Pandas
- Matplotlib
- Scikit-learn

---

## Project Structure

```text
LLM-Hallucination-Analysis/
├── data/
│   └── qa_data.json
├── hallucination_analysis.ipynb
├── requirements.txt
└── README.md
```

- `data/qa_data.json`: HaluEval QA dataset
- `hallucination_analysis.ipynb`: Data processing, analysis, visualizations, and classification
- `requirements.txt`: Python packages required to run the project
- `README.md`: Project description and instructions

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/jiinjang/LLM-Hallucination-Analysis.git
cd LLM-Hallucination-Analysis
```

### 2. Create and Activate a Virtual Environment

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

### 3. Install the Required Packages

```bash
pip install -r requirements.txt
```

### 4. Start Jupyter Lab

```bash
jupyter lab
```

Open `hallucination_analysis.ipynb` and run the cells in order.

---

## Analysis Methods

### 1. Answer Length Analysis

Each answer is split by spaces, and the number of words is counted. The average lengths and distributions of correct and hallucinated answers are then compared.

### 2. Word Frequency Analysis

The answers are converted to lowercase and divided into individual words. Pandas `value_counts()` is used to identify frequently occurring words in correct and hallucinated answers.

### 3. Text Similarity Analysis

`TfidfVectorizer` converts the knowledge and answers into numerical vectors. Cosine similarity then measures how similar each answer is to its supporting knowledge.

### 4. Hallucination Classification

A logistic regression model is trained using answer length and knowledge similarity as input features.

The data is split by question so that the correct and hallucinated answers from the same question cannot appear in different training and test sets.

---

## Main Results

### Answer Length

- Average correct answer length: approximately 2.22 words
- Average hallucinated answer length: approximately 10.99 words

In the HaluEval QA dataset, hallucinated answers tend to be much longer than correct answers.

### Similarity to the Supporting Knowledge

- Average correct answer similarity: 0.323
- Average hallucinated answer similarity: 0.357

Unexpectedly, hallucinated answers have a slightly higher average similarity. One possible explanation is that hallucinated answers are longer and contain more words found in the supporting knowledge.

### Classification Result

The logistic regression model achieves approximately 94.5% test accuracy using answer length and text similarity.

This result may be strongly affected by the construction of the HaluEval dataset. It should not be interpreted as evidence that the model would achieve the same performance on all real-world LLM responses.

---

## Conclusion

In the HaluEval QA dataset, hallucinated answers tend to be longer than correct answers. The results also show that greater similarity to the supporting knowledge does not always indicate a correct answer.

The model achieves high classification accuracy using only answer length and text similarity. However, it may be learning patterns specific to this dataset rather than general characteristics of all LLM hallucinations.

Future work could evaluate the approach on other datasets and include additional text features to test how well the model generalizes.

---

## References

- [HaluEval GitHub Repository](https://github.com/RUCAIBox/HaluEval)
- Li, J., Cheng, X., Zhao, W. X., Nie, J. Y., & Wen, J. R. (2023).  
  *HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models.*
