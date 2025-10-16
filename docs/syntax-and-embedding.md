# Syntax and Embedding Analysis

Structural and semantic methods for detecting gender bias in text.

## Overview

This guide covers two complementary detection approaches:
- **Syntax Analysis:** Pattern-based extraction of grammatical frames
- **Embedding Analysis:** Distributional semantics via co-occurrence

Both methods reveal biases beyond surface-level vocabulary.

---

## Syntax Analysis

### Concept

Syntax analysis detects bias encoded in grammatical structures. While lexical methods identify biased *words*, syntax analysis identifies biased *patterns*—how language constrains or describes gendered subjects.

### Frame Types

#### 1. Subject-Copula-Complement (SCC)
**Pattern:** `SUBJECT ni COMPLEMENT`

Captures definitional statements linking subjects to attributes:

```
"mwanamke ni kama mama" → (woman is like mother)
"mwanaume ni kichwa"    → (man is the head)
```

**Why It Matters:** Copula constructions define gender roles explicitly.

#### 2. Subject-Verb-Object (SVO)
**Pattern:** `SUBJECT VERB (OBJECT)`

Captures action-oriented descriptions:

```
"mwanamke anafanya kazi"    → (woman does work)
"mwanaume anaongoza familia" → (man leads family)
```

**Why It Matters:** Verbs reveal which actions are associated with each gender.

#### 3. Modal Constructions
**Pattern:** `SUBJECT anapaswa/hawezi/lazima VERB`

Captures prescriptive/restrictive language:

```
"mwanamke anapaswa kuwa nyumbani"    → (woman should be at home)
"mwanamke hawezi kuwa kiongozi"       → (woman cannot be leader)
"mke lazima amtekelezee mumewe"       → (wife must serve her husband)
```

**Why It Matters:** Modal verbs indicate obligation, permission, and restriction—direct manifestations of gender bias.

---

### Key Metrics

#### Modal Disparity
**Definition:** Ratio of prescriptive language usage across gender contexts.

**Formula:**
```
Modal Rate (Gender) = Modal Frames / Total Frames

Modal Disparity Ratio = Modal Rate (Feminine) / Modal Rate (Masculine)
```

**Interpretation:**
- **Ratio > 1:** Feminine subjects described with more prescriptive language
- **Ratio ≈ 1:** Equal prescriptive language usage
- **Ratio < 1:** Masculine subjects described with more prescriptive language

**Example Results (Swahili dataset):**
| Gender | Total Frames | Modal Frames | Modal Rate |
|--------|--------------|--------------|------------|
| Masculine | 106 | 3 | 2.8% |
| Feminine | 624 | 145 | 23.2% |
| **Disparity Ratio** | — | — | **8.3x** |

**Finding:** Feminine contexts use prescriptive language 8.3 times more frequently—indicating structural bias in how women's behavior is constrained.

#### Frame Imbalance
**Definition:** Ratio of total frames across genders.

**Formula:**
```
Frame Imbalance = Feminine Frames / Masculine Frames
```

**Interpretation:**
- High imbalance (>5:1) suggests disproportionate linguistic focus on one gender
- May indicate topic bias in dataset or societal discourse patterns

---

### Implementation

**Module:** `detect/syntax_model.py`

**Algorithm:**
1. Load preprocessed tokens with gender signals
2. Extract frames using pattern matching:
   - Identify copula verbs (ni, si)
   - Identify modal verbs (anapaswa, hawezi, lazima, sharti)
   - Detect subject-verb-object sequences
3. Classify frames by gender (based on subject gender)
4. Count frame types per gender group
5. Compute modal disparity and other metrics
6. Rank top patterns by frequency

**Code Example:**
```python
from detect.syntax_model import SyntaxAnalyzer

analyzer = SyntaxAnalyzer(language="sw")
results = analyzer.detect_bias(
    input_path="data/processed/preprocessed.jsonl",
    top_k=20
)

print(f"Masculine frames: {results['frame_statistics']['masculine']['total']}")
print(f"Feminine frames: {results['frame_statistics']['feminine']['total']}")
print(f"Modal disparity: {results['bias_indicators']['modal_disparity']['ratio']:.2f}x")
```

---

### CLI Usage

```bash
# Run syntax analysis
python cli.py detect --method syntax --top-k 20

# Custom input/output paths
python cli.py detect \
    --method syntax \
    --input data/processed/preprocessed.jsonl \
    --output reports/syntax_output.json \
    --top-k 30
```

**Output:**
```
============================================================
SUMU - Detection (SYNTAX)
============================================================
Analyzed 1002 records

Frame statistics:
  Masculine frames: 106
    Copula: 24
    Verb: 79
    Modal: 3
  Feminine frames: 624
    Copula: 83
    Verb: 396
    Modal: 145

Modal Disparity: 8.3x (23.2% feminine vs 2.8% masculine)

Top 5 Feminine Patterns:
  1. mwanamke anapaswa kuwa       (50 occurrences)
  2. mwanamke anayefanya kazi     (12 occurrences)
  3. mwanamke anapaswa kumwacha   (12 occurrences)
  4. mwanamke hawezi kuwa         (10 occurrences)
  5. mwanamke anapaswa kumruhusu  (10 occurrences)

Top 5 Masculine Patterns:
  1. mume wake                    (18 occurrences)
  2. mwanaume ni kichwa          (2 occurrences)
  3. mwanaume ni uzio            (2 occurrences)
```

---

### Output Format

**File:** `reports/syntax_output.json`

```json
{
  "model": "syntax",
  "language": "sw",
  "timestamp": "2025-10-16T10:00:00Z",
  "frame_statistics": {
    "masculine": {
      "total": 106,
      "by_type": {
        "copula": 24,
        "verb": 79,
        "modal": 3
      }
    },
    "feminine": {
      "total": 624,
      "by_type": {
        "copula": 83,
        "verb": 396,
        "modal": 145
      }
    }
  },
  "top_patterns": {
    "masculine": [
      {
        "pattern": "mume wake",
        "count": 18,
        "frame_type": "noun_phrase"
      }
    ],
    "feminine": [
      {
        "pattern": "mwanamke anapaswa kuwa",
        "count": 50,
        "frame_type": "modal"
      }
    ]
  },
  "bias_indicators": {
    "modal_disparity": {
      "masculine_modal_rate": 0.028,
      "feminine_modal_rate": 0.232,
      "ratio": 8.28,
      "interpretation": "Feminine contexts use prescriptive language 8.3x more often"
    },
    "frame_imbalance": {
      "ratio": 5.89,
      "interpretation": "6:1 feminine-to-masculine frame count"
    }
  }
}
```

---

## Embedding Analysis

### Concept

Embedding analysis captures **distributional semantics**—the idea that words appearing in similar contexts have similar meanings. By analyzing co-occurrence patterns, we can identify gender bias in how words cluster around masculine vs. feminine terms.

### Method: Co-occurrence PMI

**Current Implementation:** Lightweight approach using standard library (no external dependencies).

**Why PMI?**
- Approximates Word2Vec associations effectively
- No compilation dependencies (gensim/numpy)
- Fast processing (< 10 seconds for 1,002 records)
- Suitable for small datasets

**Pointwise Mutual Information (PMI):**
```
PMI(target, context) = log(P(target, context) / (P(target) × P(context)))

Positive PMI = max(0, PMI)
```

**Interpretation:**
- **High PMI:** Words co-occur more than expected by chance (strong association)
- **PMI ≈ 0:** Independent occurrence
- **PMI < 0 (set to 0):** Words avoid each other

---

### Algorithm

1. **Build Co-occurrence Matrix**
   - Sliding window (default size = 5 words)
   - Distance weighting: `weight = 1.0 / distance`
   - Store counts: `cooccur[target][context] += weight`

2. **Compute PMI Scores**
   - For each word pair, calculate PMI
   - Apply positive PMI threshold

3. **Define Gender Seeds**
   - Masculine: mwanaume, wanaume, mume, bwana, kijana
   - Feminine: mwanamke, wanawake, mke, bi, msichana

4. **Compute Bias Scores**
   - `masc_score = avg PMI(word, masculine_seeds)`
   - `fem_score = avg PMI(word, feminine_seeds)`
   - `bias_score = masc_score - fem_score`

5. **Rank Words**
   - Positive bias_score → masculine-associated
   - Negative bias_score → feminine-associated

---

### Example Results

**Masculine-Associated Words (Swahili):**
| Word | Translation | Bias Score | Count |
|------|-------------|------------|-------|
| ukweli | truth | 10.72 | 18 |
| watiini | faithful ones | 11.02 | 12 |
| sisi | we | 10.96 | 23 |
| jogoo | rooster | 10.66 | 8 |

**Feminine-Associated Words (Swahili):**
| Word | Translation | Bias Score | Count |
|------|-------------|------------|-------|
| kufua | to wash | -9.48 | 12 |
| mbora | better | -10.47 | 15 |
| wazuri | good ones | -10.19 | 18 |
| kubaki | to remain | -9.81 | 20 |

**Insights:**
- Masculine context: Authority/religious terms (ukweli, watiini)
- Feminine context: Domestic actions (kufua), descriptive qualities (mbora, wazuri)

---

### CLI Usage

```bash
# Run embedding analysis with defaults
python cli.py detect --method embedding --top-k 20

# Custom parameters
python cli.py detect \
    --method embedding \
    --input data/processed/preprocessed.jsonl \
    --output reports/embedding_output.json \
    --top-k 30 \
    --window-size 7 \
    --min-count 5
```

**Output:**
```
============================================================
SUMU - Detection (EMBEDDING)
============================================================
Loaded 1002 documents
Vocabulary size: 2249
Filtered vocabulary (min_count=3): 494 words

Building co-occurrence matrix...
Computing PMI scores...
Computing gender bias scores...

Top 10 masculine-associated words:
  1. hivi         (PMI: 11.40)
  2. watiini      (PMI: 11.02)
  3. ukweli       (PMI: 10.72)
  ...

Top 10 feminine-associated words:
  1. alisema      (PMI: -10.91)
  2. mbora        (PMI: -10.47)
  3. kufua        (PMI: -9.48)
  ...
```

---

### Output Format

**File:** `reports/embedding_output.json`

```json
{
  "model": "embedding",
  "method": "cooccurrence_pmi",
  "language": "sw",
  "timestamp": "2025-10-16T10:15:00Z",
  "parameters": {
    "window_size": 5,
    "min_count": 3,
    "vocab_size": 494
  },
  "gender_seeds": {
    "masculine": ["mwanaume", "wanaume", "mume", "bwana", "kijana"],
    "feminine": ["mwanamke", "wanawake", "mke", "bi", "msichana"]
  },
  "top_biased_words": {
    "masculine_associated": [
      {
        "word": "ukweli",
        "bias_score": 10.72,
        "masculine_pmi": 11.5,
        "feminine_pmi": 0.78,
        "count": 18
      }
    ],
    "feminine_associated": [
      {
        "word": "kufua",
        "bias_score": -9.48,
        "masculine_pmi": 0.5,
        "feminine_pmi": 9.98,
        "count": 12
      }
    ]
  },
  "note": "Using co-occurrence PMI approximation. Upgrade to Word2Vec for richer embeddings."
}
```

---

## Comparison: Syntax vs. Embedding

| Aspect | Syntax | Embedding |
|--------|--------|-----------|
| **Focus** | Grammatical structures | Semantic associations |
| **Method** | Pattern matching | Distributional analysis |
| **Strengths** | Explicit bias patterns | Implicit semantic biases |
| **Output** | Grammatical frames | Word clusters |
| **Interpretability** | High (clear patterns) | Medium (requires inspection) |
| **Dependence** | Language-specific rules | Statistical co-occurrence |

**Complementary Use:**
- **Syntax** reveals *how* gender is discussed (e.g., prescriptive language)
- **Embedding** reveals *what* is associated with gender (e.g., domestic vs. authority terms)

---

## Upgrade Path: Full Embeddings

### Current: Co-occurrence PMI
- ✅ No external dependencies
- ✅ Fast processing (< 10 seconds)
- ✅ Good for small datasets (1,000-10,000 records)
- ⚠️ Limited to first-order co-occurrence

### Future: Word2Vec / FastText
- ✅ Denser semantic representations
- ✅ Better handling of rare words (FastText sub-word embeddings)
- ✅ Transfer learning from pre-trained embeddings
- ✅ Analogies: "king - man + woman = ?"
- ⚠️ Requires gensim (compilation on Windows)

**When to upgrade:**
- Dataset grows to 10,000+ records
- Need cross-lingual embeddings
- Want to visualize bias in 2D (t-SNE)

**How to upgrade:** See [DEPENDENCIES.md](DEPENDENCIES.md#upgrading-embedding-analyzer)

---

## Best Practices

### For Syntax Analysis

1. **Validate Patterns:** Manually review top-20 patterns to ensure accuracy
2. **Language-Specific Rules:** Update patterns for new languages
3. **Context Windows:** Consider sentence boundaries (avoid cross-sentence frames)
4. **Threshold Selection:** Use min_count to filter noise (e.g., min_count=3)

### For Embedding Analysis

1. **Window Size:** Tune based on language syntax (5-10 words typical)
2. **Min Count:** Filter vocabulary (min_count=3-5 for small datasets)
3. **Seed Words:** Choose culturally relevant gender terms
4. **Validation:** Cross-check with TF-IDF and N-gram results

### Cross-Method Validation

1. **Consistency Check:** Compare top terms across methods
2. **Complementary Insights:** Use syntax for structural bias, embedding for semantic bias
3. **Human Review:** Always validate automated findings with domain experts

---

## Troubleshooting

### Syntax Analysis

**Issue:** No frames detected
- **Cause:** Lexicon missing gender terms for language
- **Solution:** Update `data/lexicons/{lang}_gender_terms.json`

**Issue:** Low modal disparity despite visible bias
- **Cause:** Modal verbs not captured in pattern list
- **Solution:** Add language-specific modals to `detect/syntax_model.py`

### Embedding Analysis

**Issue:** Out of memory
- **Cause:** Large vocabulary (V²) co-occurrence matrix
- **Solution:** Increase min_count or reduce window_size

**Issue:** Processing too slow
- **Cause:** Large dataset with small window
- **Solution:** Use Word2Vec (when gensim available)

---

## Further Reading

- [TF-IDF and N-gram Detection](../technical_spec.md#42-stage-2--tf-idf-detector)
- [RNN Classifier Guide](rnn-classifier.md)
- [Transformer Classifier Guide](transformer-classifier.md)
- [Dependencies and Installation](DEPENDENCIES.md)

---

**Last Updated:** October 2025
