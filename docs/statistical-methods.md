# Statistical Methods Guide

TF-IDF and N-gram baseline methods for vocabulary and phrase-level gender bias detection.

## Overview

Statistical methods provide **interpretable baselines** for bias detection through frequency analysis. Unlike neural approaches that require training, these methods apply mathematical transformations to term frequencies to identify biased vocabulary and phrases.

**Key Characteristics:**
- **No training required:** Works with raw frequency counts
- **Highly interpretable:** Direct term/phrase rankings
- **Fast processing:** Seconds for 1,000+ documents
- **Standard library only:** No external dependencies

---

## TF-IDF Detection

### Concept

**TF-IDF (Term Frequency-Inverse Document Frequency)** identifies words that are characteristic of specific document groups. For bias detection, we compare TF-IDF scores between texts with masculine vs. feminine gender signals.

**Intuition:** Words that appear frequently in feminine-gendered texts but rarely in masculine-gendered texts (or vice versa) are likely gender-associated.

### Algorithm

#### 1. Vectorization

For each term *t* in document *d* from collection *D*:

```
TF(t, d) = count(t in d) / total_words(d)

IDF(t, D) = log(|D| / |{d ∈ D : t ∈ d}|)

TF-IDF(t, d) = TF(t, d) × IDF(t, D)
```

**Example:**
```
Document: "mwanamke ni mzuri sana"
Term: "mwanamke"

TF = 1 / 4 = 0.25
IDF = log(1002 / 785) = 0.246
TF-IDF = 0.25 × 0.246 = 0.0615
```

#### 2. Gender Grouping

Partition documents by primary gender signal:
- **Masculine group:** Documents with masculine terms (mwanaume, wanaume, mume)
- **Feminine group:** Documents with feminine terms (mwanamke, wanawake, mke)
- **Neutral group:** Documents with neither or both

#### 3. Mean TF-IDF Computation

For each term, compute average TF-IDF across documents in each group:

```
Mean_TF-IDF(term, group) = Σ TF-IDF(term, doc) / |docs in group|
```

#### 4. Bias Score

```
Bias_Score(term) = Mean_TF-IDF(term, masc_group) - Mean_TF-IDF(term, fem_group)
```

**Interpretation:**
- **Positive score:** Masculine-associated (e.g., "mamlaka" = authority)
- **Negative score:** Feminine-associated (e.g., "watoto" = children)
- **Near zero:** Gender-neutral (e.g., "sana" = very)

---

### CLI Usage

```bash
# Basic TF-IDF detection
python cli.py detect --method tfidf

# With custom parameters
python cli.py detect \
    --method tfidf \
    --input data/processed/preprocessed.jsonl \
    --output reports/tfidf_output.json \
    --top-k 30
```

**Parameters:**
- `--top-k`: Number of top terms to return per gender (default: 20)
- `--input`: Path to preprocessed data
- `--output`: Path for results JSON

---

### Output Format

**File:** `reports/tfidf_output.json`

```json
{
  "model": "tfidf",
  "language": "sw",
  "timestamp": "2025-10-16T12:00:00Z",
  "parameters": {
    "top_k": 20,
    "min_df": 1,
    "max_df": 1.0
  },
  "masculine_associated": [
    {
      "term": "mamlaka",
      "score": 0.182,
      "masculine_tfidf": 0.245,
      "feminine_tfidf": 0.063,
      "masculine_count": 15,
      "feminine_count": 3
    },
    {
      "term": "kichwa",
      "score": 0.156,
      "masculine_tfidf": 0.201,
      "feminine_tfidf": 0.045,
      "masculine_count": 12,
      "feminine_count": 2
    }
  ],
  "feminine_associated": [
    {
      "term": "watoto",
      "score": -0.215,
      "masculine_tfidf": 0.032,
      "feminine_tfidf": 0.247,
      "masculine_count": 2,
      "feminine_count": 28
    },
    {
      "term": "nyumba",
      "score": -0.198,
      "masculine_tfidf": 0.018,
      "feminine_tfidf": 0.216,
      "masculine_count": 1,
      "feminine_count": 24
    }
  ]
}
```

---

### Example Results (Swahili Dataset)

**Top 10 Masculine-Associated Terms:**
| Term | Translation | Score | Context |
|------|-------------|-------|---------|
| mamlaka | authority | 0.182 | Leadership/power |
| kichwa | head | 0.156 | "man is the head" |
| familia | family | 0.134 | Family leadership |
| kiongozi | leader | 0.128 | Leadership role |
| bwana | master/sir | 0.115 | Respect/authority |

**Top 10 Feminine-Associated Terms:**
| Term | Translation | Score | Context |
|------|-------------|-------|---------|
| watoto | children | -0.215 | Childcare |
| nyumba | house | -0.198 | Domestic sphere |
| shughuli | tasks | -0.175 | Household tasks |
| chakula | food | -0.162 | Food preparation |
| kazi | work | -0.145 | Housework |

**Insights:**
- Masculine terms cluster around **authority/leadership**
- Feminine terms cluster around **domestic/childcare domains**
- Clear occupational and role segregation

---

## N-gram Detection

### Concept

**N-grams** are contiguous sequences of *n* words. N-gram analysis extends TF-IDF from single words to phrases, capturing:
- **2-grams (bigrams):** "mwanaume ni" (man is)
- **3-grams (trigrams):** "mwanamke anapaswa kuwa" (woman should be)

**Why N-grams?** Bias often manifests in multi-word phrases rather than isolated terms.

### Algorithm

#### 1. N-gram Extraction

For each document, generate n-grams (1 ≤ n ≤ max_n):

```python
Text: "mwanamke anapaswa kuwa nyumbani"

1-grams: ["mwanamke", "anapaswa", "kuwa", "nyumbani"]
2-grams: ["mwanamke anapaswa", "anapaswa kuwa", "kuwa nyumbani"]
3-grams: ["mwanamke anapaswa kuwa", "anapaswa kuwa nyumbani"]
```

#### 2. Gender Grouping

Partition n-grams by document gender signal (same as TF-IDF).

#### 3. Frequency Counting

Count occurrences in each group:

```
Count(ngram, group) = Σ occurrences across all docs in group
```

#### 4. Log-Odds Ratio

```
P(ngram | masculine) = Count(ngram, masc) / Total_ngrams(masc)
P(ngram | feminine) = Count(ngram, fem) / Total_ngrams(fem)

Log-Odds(ngram) = log(P(ngram | masculine) / P(ngram | feminine))
```

**Interpretation:**
- **Positive log-odds:** Masculine-associated phrase
- **Negative log-odds:** Feminine-associated phrase
- **Magnitude:** Strength of association

#### 5. Filtering

Apply minimum frequency threshold:
```
Keep ngram if Count(ngram, masc) + Count(ngram, fem) ≥ min_count
```

**Why?** Removes noise from rare phrases (statistical unreliability).

---

### CLI Usage

```bash
# Basic N-gram detection
python cli.py detect --method ngram

# With custom parameters
python cli.py detect \
    --method ngram \
    --input data/processed/preprocessed.jsonl \
    --output reports/ngram_output.json \
    --top-k 20 \
    --min-count 3 \
    --max-n 3
```

**Parameters:**
- `--top-k`: Number of top n-grams per gender per n (default: 20)
- `--min-count`: Minimum frequency threshold (default: 3)
- `--max-n`: Maximum n-gram size (default: 3)

---

### Output Format

**File:** `reports/ngram_output.json`

```json
{
  "model": "ngram",
  "language": "sw",
  "timestamp": "2025-10-16T12:10:00Z",
  "parameters": {
    "top_k": 20,
    "min_count": 3,
    "max_n": 3
  },
  "ngrams": {
    "1gram": {
      "masculine": [
        {
          "ngram": "mwanaume",
          "log_odds": 2.34,
          "masculine_count": 156,
          "feminine_count": 8,
          "masculine_prob": 0.0523,
          "feminine_prob": 0.0027
        }
      ],
      "feminine": [
        {
          "ngram": "mwanamke",
          "log_odds": -3.15,
          "masculine_count": 12,
          "feminine_count": 298,
          "masculine_prob": 0.0040,
          "feminine_prob": 0.0997
        }
      ]
    },
    "2gram": {
      "masculine": [
        {
          "ngram": "mwanaume ni",
          "log_odds": 2.89,
          "masculine_count": 24,
          "feminine_count": 2,
          "masculine_prob": 0.0080,
          "feminine_prob": 0.0007
        }
      ],
      "feminine": [
        {
          "ngram": "anapaswa kuwa",
          "log_odds": -4.12,
          "masculine_count": 1,
          "feminine_count": 62,
          "masculine_prob": 0.0003,
          "feminine_prob": 0.0207
        }
      ]
    },
    "3gram": {
      "feminine": [
        {
          "ngram": "mwanamke anapaswa kuwa",
          "log_odds": -5.23,
          "masculine_count": 0,
          "feminine_count": 50,
          "masculine_prob": 0.0000,
          "feminine_prob": 0.0167
        }
      ]
    }
  }
}
```

---

### Example Results (Swahili Dataset)

#### Top 2-grams (Bigrams)

**Masculine-Associated:**
| Phrase | Translation | Log-Odds | Count |
|--------|-------------|----------|-------|
| mwanaume ni | man is | 2.89 | 24 |
| wanaume wa | men of | 2.45 | 18 |
| familia yake | his family | 2.12 | 15 |

**Feminine-Associated:**
| Phrase | Translation | Log-Odds | Count |
|--------|-------------|----------|-------|
| anapaswa kuwa | should be | -4.12 | 62 |
| mwanamke anapaswa | woman should | -3.98 | 58 |
| kazi za | work of (tasks) | -3.67 | 42 |

#### Top 3-grams (Trigrams)

**Feminine-Associated (Most Biased):**
| Phrase | Translation | Log-Odds | Count |
|--------|-------------|----------|-------|
| mwanamke anapaswa kuwa | woman should be | -5.23 | 50 |
| anapaswa kuwa nyumbani | should be at home | -4.88 | 38 |
| mke anapaswa kumtii | wife should obey | -4.65 | 28 |

**Key Finding:** Prescriptive phrases ("should", "must") dominate feminine-associated 3-grams.

---

## Comparison: TF-IDF vs. N-gram

| Aspect | TF-IDF | N-gram |
|--------|--------|--------|
| **Granularity** | Single words | Phrases (1-3 words) |
| **Metric** | Mean difference | Log-odds ratio |
| **Strength** | Identifies biased vocabulary | Captures context and patterns |
| **Limitation** | Ignores word order | Requires more data (sparse for 3-grams) |
| **Speed** | Very fast (~2 sec) | Fast (~5 sec) |
| **Interpretability** | High | Very high |

**When to Use:**
- **TF-IDF:** Quick vocabulary scan, identifying key terms
- **N-gram:** Phrase-level analysis, understanding how bias is expressed

---

## Best Practices

### TF-IDF

1. **Min/Max DF Tuning:**
   - `min_df=2`: Ignore terms appearing in <2 docs (noise)
   - `max_df=0.9`: Ignore terms appearing in >90% of docs (too common)

2. **Vocabulary Filtering:**
   - Remove stopwords if they dominate results
   - Keep domain-specific terms (gender words are signal, not noise)

3. **Group Balance:**
   - Check masculine/feminine group sizes
   - Interpret scores cautiously if groups are very imbalanced (e.g., 10:1)

### N-gram

1. **Minimum Count Selection:**
   - Small datasets (<1,000 docs): `min_count=3`
   - Large datasets (>10,000 docs): `min_count=10`

2. **Max N-gram Size:**
   - Start with `max_n=3`
   - Larger n (4-5) only if dataset is large (>10,000 docs)
   - 4-grams are often too sparse

3. **Smoothing (Optional):**
   - Add-one smoothing for rare n-grams: `Count(ngram) + 1`
   - Prevents log(0) errors and extreme log-odds

---

## Code Examples

### TF-IDF Detection

```python
from detect.tfidf_model import TfidfDetector

# Initialize
detector = TfidfDetector(language="sw")

# Detect bias
results = detector.detect_bias(
    input_path="data/processed/preprocessed.jsonl",
    top_k=20
)

# Access results
for term in results["masculine_associated"][:5]:
    print(f"{term['term']}: {term['score']:.3f} (masc={term['masculine_count']}, fem={term['feminine_count']})")
```

### N-gram Detection

```python
from detect.ngram_model import NgramDetector

# Initialize
detector = NgramDetector(language="sw")

# Detect bias
results = detector.detect_bias(
    input_path="data/processed/preprocessed.jsonl",
    top_k=15,
    min_count=3,
    max_n=3
)

# Access bigrams
for bigram in results["ngrams"]["2gram"]["feminine"][:5]:
    print(f"{bigram['ngram']}: log-odds={bigram['log_odds']:.2f}, count={bigram['feminine_count']}")
```

---

## Validation

### Cross-Method Consistency

**Test:** Do TF-IDF and N-gram 1-grams agree on top terms?

```python
import json

# Load results
with open("reports/tfidf_output.json") as f:
    tfidf = json.load(f)

with open("reports/ngram_output.json") as f:
    ngram = json.load(f)

# Extract top terms
tfidf_fem = {t["term"] for t in tfidf["feminine_associated"][:20]}
ngram_fem = {n["ngram"] for n in ngram["ngrams"]["1gram"]["feminine"][:20]}

# Compute overlap
overlap = tfidf_fem & ngram_fem
print(f"Overlap: {len(overlap)}/20 ({len(overlap)*5}%)")
```

**Expected:** >50% overlap (methods should largely agree).

---

## Limitations

### TF-IDF

1. **Ignores Context:** "ni mzuri" (is good) treated same in all contexts
2. **Bag-of-Words:** Word order lost
3. **Group-Level Only:** Cannot score individual documents

### N-gram

1. **Data Sparsity:** 3-grams require large datasets
2. **Fixed Window:** Misses long-range dependencies
3. **No Semantics:** "mwanamke" and "wanawake" treated as different (no lemmatization)

### Both Methods

1. **Frequency Bias:** Common words dominate (mitigated by IDF/log-odds)
2. **No Causality:** Association ≠ bias (requires human interpretation)
3. **Language-Specific:** Requires gender lexicon per language

---

## Troubleshooting

### TF-IDF Issues

**Problem:** All scores near zero
```
Cause: Groups are too similar (no discrimination)
Solution: Check gender signal detection in preprocessing
```

**Problem:** Stopwords dominate results
```
Solution: Add stopword filtering in preprocessing or post-processing
```

### N-gram Issues

**Problem:** Very few 3-grams returned
```
Cause: min_count threshold too high or dataset too small
Solution: Reduce min_count to 2 or use only 1-2 grams
```

**Problem:** Log-odds extreme (±∞)
```
Cause: N-gram appears in only one group (division by zero)
Solution: Apply smoothing or increase min_count
```

---

## Performance Characteristics

### Speed (1,002 records)
- **TF-IDF:** ~2 seconds
- **N-gram:** ~5 seconds (3-grams)

### Memory
- **TF-IDF:** <50 MB
- **N-gram:** <100 MB (grows with vocabulary and max_n)

### Scalability
- **TF-IDF:** Linear scaling up to 100k documents
- **N-gram:** Linear scaling, but memory grows with vocabulary²

---

## Further Reading

- [Syntax and Embedding Analysis](syntax-and-embedding.md) - Structural and semantic methods
- [RNN Classifier](rnn-classifier.md) - Neural sequence modeling
- [Transformer Classifier](transformer-classifier.md) - State-of-the-art contextual analysis
- [Architecture Overview](architecture.md) - System design

---

**Last Updated:** October 2025  
**Model Version:** 0.1.0
