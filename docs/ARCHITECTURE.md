# BFSI AI Assistant - Technical Architecture Documentation

## System Overview

The BFSI Call Center AI Assistant is designed as a multi-tier intelligent response system that prioritizes accuracy, compliance, and efficiency. The system implements a fail-safe architecture where each tier serves as a fallback mechanism while maintaining strict safety guardrails.

## Core Design Principles

### 1. Safety First
- All queries and responses pass through guardrail validation
- No generation of sensitive financial data
- Strict compliance with banking regulations
- Sanitization of all outputs

### 2. Accuracy Over Speed
- Prioritize curated dataset responses (100% accurate)
- Use generation only when necessary
- Ground responses in retrieved knowledge when possible

### 3. Local Execution
- No external API dependencies for inference
- All models run on local hardware
- Data privacy and compliance maintained

### 4. Graceful Degradation
- Multi-tier fallback mechanism
- Clear confidence scoring
- Transparent tier identification

## Detailed Architecture

### Layer 1: Input Processing and Validation

**Component:** Guardrails Module (`guardrails.py`)

**Responsibilities:**
1. Query validation against blocked topics
2. Domain verification (BFSI-specific)
3. Sensitive information request detection

**Implementation Details:**

```python
Validation Process:
1. Convert query to lowercase
2. Check against blocked_topics list
3. Verify presence of allowed domain keywords
4. Detect patterns requesting sensitive info
5. Return (is_valid, error_message)
```

**Blocked Patterns:**
- Credentials: password, pin, otp, cvv
- Personal data: SSN, account numbers
- Out-of-domain: Non-BFSI topics

**Performance:** O(1) for most checks, minimal latency (<1ms)

---

### Layer 2: Tier 1 - Dataset Matcher

**Component:** Dataset Matcher Module (`dataset_matcher.py`)

**Technology Stack:**
- Sentence Transformers (all-MiniLM-L6-v2)
- Cosine similarity search
- Pre-computed embeddings

**Algorithm:**

```
Input: User query Q
Process:
1. Encode Q → embedding E_q
2. Compute cosine_sim(E_q, E_dataset) → scores[]
3. best_match = argmax(scores)
4. If scores[best_match] >= threshold (0.85):
     Return dataset[best_match].output
5. Else:
     Return None
```

**Why This Works:**
- Semantic similarity captures intent beyond exact matches
- High threshold (0.85) ensures only strong matches return
- Pre-computed embeddings make search fast (O(n) but vectorized)

**Performance:**
- Embedding generation: ~10ms
- Similarity search: ~5ms (150 items)
- Total latency: <20ms

**Advantages:**
- Zero hallucination for matched queries
- Instant responses
- Consistent quality

**Limitations:**
- Requires comprehensive dataset
- Cannot handle truly novel queries
- Threshold tuning needed

---

### Layer 3: Tier 2 - Fine-Tuned Small Language Model

**Component:** SLM Handler Module (`slm_handler.py`)

**Base Model:** TinyLlama-1.1B-Chat-v1.0

**Why TinyLlama?**
- Compact: 1.1B parameters
- Fast: Runs efficiently on CPU
- Capable: Good instruction-following
- Open: Fully local, no API costs

**Fine-Tuning Strategy: LoRA (Low-Rank Adaptation)**

```
Original Model Parameters: 1.1B
LoRA Trainable Parameters: ~4M (0.36%)
Training Time: 1-2 hours (CPU), 15-30 min (GPU)
Memory Footprint: ~4GB
```

**LoRA Configuration:**
```yaml
Rank (r): 8
Alpha: 16
Target Modules: q_proj, v_proj (attention weights)
Dropout: 0.05
```

**Training Process:**

```
1. Load base TinyLlama model
2. Freeze base parameters
3. Add LoRA adapters to attention layers
4. Train only adapters on Alpaca dataset
5. Save adapter weights (~16MB)
```

**Inference Process:**

```
Input: Query + Optional Context
Process:
1. Format with instruction template
2. Tokenize (max_length=512)
3. Generate (temperature=0.3, top_p=0.9)
4. Extract response from output
5. Return generated text
```

**Prompt Template:**

```
<|system|>
You are a helpful BFSI call center assistant.
Provide accurate, professional, compliant responses.
Never guess financial numbers.
[Optional: Context from RAG]
</s>
<|user|>
{query}
</s>
<|assistant|>
```

**Performance:**
- Generation time: 2-5 seconds (CPU), 0.5-1s (GPU)
- Max tokens: 512 (configurable)
- Memory: ~4GB

**Quality Control:**
- Low temperature (0.3) for consistency
- Instruction-tuned on domain data
- Validated against guardrails post-generation

---

### Layer 4: Tier 3 - RAG Retrieval

**Component:** RAG Retriever Module (`rag_retriever.py`)

**Technology Stack:**
- ChromaDB for vector storage
- Sentence Transformers for embeddings
- Cosine similarity for retrieval

**Architecture:**

```
Knowledge Base (Documents)
    ↓
Chunking (512 tokens, 50 overlap)
    ↓
Embedding Generation
    ↓
ChromaDB Vector Store
    ↓
Query → Retrieve Top-K → Context
```

**Document Processing Pipeline:**

```python
1. Load documents from knowledge_base/*.txt
2. Split into chunks:
   - Size: 512 tokens (~2048 chars)
   - Overlap: 50 tokens (~200 chars)
3. Generate embeddings for each chunk
4. Store in ChromaDB with metadata:
   - source: filename
   - chunk_id: position in document
```

**Retrieval Process:**

```
Input: User query Q
Process:
1. Encode Q → embedding E_q
2. Query ChromaDB for top-K similar chunks
3. Filter by threshold (0.7 similarity)
4. Combine retrieved chunks → context C
5. Return C to SLM for generation
```

**When RAG is Triggered:**

```python
Complex Query Indicators:
- Keywords: how, why, explain, detail, breakdown
- Keywords: calculate, formula, policy, rule
- Keywords: terms, conditions, penalty, charges

If query contains ANY indicator → Use RAG
```

**Context Formatting:**

```
[Source: loan_policies.txt]
Chunk content here...

[Source: emi_guide.txt]
Chunk content here...
```

**Performance:**
- Indexing: One-time, ~30s for 10 documents
- Retrieval: ~50ms per query
- Top-K: 3 documents (configurable)

**Advantages:**
- Access to detailed, updated information
- Grounded responses (no hallucination)
- Easy to update (just add documents)

**Limitations:**
- Depends on knowledge base quality
- Retrieval may miss context if poorly chunked
- Requires periodic reindexing

---

### Layer 5: Response Generation and Validation

**Component:** Orchestrator Module (`orchestrator.py`)

**Decision Flow:**

```
Query Received
    ↓
Guardrails: Validate Input
    ↓
    ├─ Invalid → Return Error Message
    └─ Valid → Continue
         ↓
Tier 1: Check Dataset
    ↓
    ├─ Match Found (>0.85) → Return Stored Response
    └─ No Match → Continue
         ↓
Check Query Complexity
    ↓
    ├─ Complex → RAG Retrieval
    │     ↓
    │     ├─ Context Found → SLM + Context
    │     └─ No Context → SLM Only
    └─ Simple → SLM Only
         ↓
Generate Response
    ↓
Guardrails: Validate Output
    ↓
    ├─ Invalid → Return Safe Message
    └─ Valid → Continue
         ↓
Sanitize & Format
    ↓
Return Final Response + Metadata
```

**Response Metadata:**

```json
{
  "response": "Actual response text",
  "tier_used": "dataset|slm|rag",
  "confidence": 0.75,
  "safe": true
}
```

**Confidence Scoring:**

```
Dataset Match: 0.95 (highest)
RAG + SLM: 0.85
SLM Only: 0.75 (complex) or 0.70 (simple)
Guardrail Block: 1.0 (safe) or 0.0 (unsafe)
```

---

## Data Flow Diagrams

### Complete Request Flow

```
User Query
    ↓
┌─────────────────────┐
│  Guardrails         │
│  Input Validation   │
└─────────────────────┘
    ↓ (valid)
┌─────────────────────┐
│  Dataset Matcher    │
│  Embedding Search   │
└─────────────────────┘
    ↓ (no match)
┌─────────────────────┐
│  Complexity Check   │
└─────────────────────┘
    ↓ (complex)    ↓ (simple)
┌──────────────┐  ┌──────────────┐
│  RAG Layer   │  │              │
│  Retrieval   │  │              │
└──────────────┘  │              │
    ↓             │              │
┌─────────────────┴──────────────┴─┐
│  SLM Generation                  │
│  (with/without context)          │
└──────────────────────────────────┘
    ↓
┌─────────────────────┐
│  Guardrails         │
│  Output Validation  │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  Sanitization &     │
│  Formatting         │
└─────────────────────┘
    ↓
  Response
```

### Training Pipeline

```
Alpaca Dataset (JSON)
    ↓
┌─────────────────────┐
│  Load & Format      │
│  Instructions       │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  Tokenization       │
│  (max_len=512)      │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  Train/Test Split   │
│  (90/10)            │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  LoRA Fine-Tuning   │
│  (3 epochs)         │
└─────────────────────┘
    ↓
┌─────────────────────┐
│  Save Adapters      │
│  (~16MB)            │
└─────────────────────┘
```

## Component Integration

### Module Dependencies

```
orchestrator.py (Main)
├── guardrails.py
├── dataset_matcher.py
│   └── sentence_transformers
├── slm_handler.py
│   ├── transformers
│   └── peft (LoRA)
└── rag_retriever.py
    ├── sentence_transformers
    └── chromadb
```

### Configuration Management

All components read from `config/config.yaml`:

```yaml
Shared:
- DATASET.EMBEDDING_MODEL → Both DatasetMatcher and RAG

Model-Specific:
- MODEL.* → SLMHandler
- TRAINING.* → train_model.py
- RAG.* → RAGRetriever
- GUARDRAILS.* → Guardrails
```

## API Layer

**Framework:** FastAPI

**Endpoints:**

1. **POST /query**
   - Purpose: Process user queries
   - Input: JSON with query string
   - Output: JSON with response + metadata
   - Async: No (runs in request context)

2. **GET /health**
   - Purpose: Health check
   - Output: System status
   
3. **POST /index-knowledge-base**
   - Purpose: Reindex RAG knowledge base
   - Use: After adding new documents

**API Architecture:**

```
FastAPI Server
    ↓
CORS Middleware
    ↓
Route Handler
    ↓
BFSIAssistant (singleton)
    ↓
Process Query
    ↓
Return JSON Response
```

## Performance Characteristics

### Latency Breakdown

```
Component              CPU Time    GPU Time
─────────────────────  ──────────  ────────
Input Validation       <1ms        <1ms
Dataset Match          15-20ms     15-20ms
SLM Generation         2-5s        0.5-1s
RAG Retrieval          50-100ms    50-100ms
Output Validation      <1ms        <1ms
Total (Dataset Match)  ~20ms       ~20ms
Total (SLM Only)       2-5s        0.5-1s
Total (RAG + SLM)      2.5-5.5s    0.6-1.2s
```

### Memory Requirements

```
Component              Memory
─────────────────────  ──────────
Base TinyLlama Model   4GB
LoRA Adapters          16MB
Embeddings Cache       100-200MB
ChromaDB Index         50-100MB
Dataset Embeddings     10-50MB
Total                  ~4.5GB
```

### Scalability

**Current Capacity:**
- Single instance: 10-20 queries/min (CPU)
- Single instance: 60-100 queries/min (GPU)

**Scaling Options:**
1. Horizontal: Multiple API instances
2. Vertical: Better hardware (GPU)
3. Caching: Cache dataset matches
4. Load balancing: Distribute across servers

## Security Considerations

### Input Security

1. **Length Limits:** Max 500 chars per query
2. **Rate Limiting:** TBD in production
3. **Injection Prevention:** No SQL/code execution
4. **Sanitization:** All inputs validated

### Output Security

1. **Sensitive Data Masking:** Regex-based detection
2. **Response Length Limits:** Max 300 chars
3. **Compliance Footers:** Added to financial advice
4. **No Hallucination:** High-confidence requirements

### Data Privacy

1. **Local Processing:** No external API calls
2. **No Logging of PII:** Sanitized logs only
3. **Session Isolation:** Stateless design
4. **HTTPS Required:** In production

## Compliance Framework

### Regulatory Alignment

**RBI Guidelines:**
- No unauthorized financial advice
- Clear disclaimers on rate information
- No guarantee of loan approval

**Data Protection:**
- No storage of user credentials
- Minimal data retention
- Audit trail for all queries

### Audit Trail

```json
{
  "timestamp": "2025-01-15T10:30:00Z",
  "query_hash": "sha256(...)",
  "tier_used": "dataset",
  "confidence": 0.95,
  "guardrail_triggered": false,
  "response_length": 245
}
```

## Monitoring and Observability

### Key Metrics

1. **Usage Metrics:**
   - Queries per minute
   - Tier distribution (dataset vs SLM vs RAG)
   - Average confidence scores

2. **Performance Metrics:**
   - Response latency (p50, p95, p99)
   - Generation time
   - Retrieval time

3. **Quality Metrics:**
   - Guardrail rejection rate
   - User satisfaction (if feedback available)
   - Escalation rate

### Logging Strategy

```python
# Using loguru for structured logging
logger.info(f"Query processed: tier={tier}, confidence={conf:.2f}")
logger.warning(f"Guardrail triggered: {reason}")
logger.error(f"Generation failed: {error}")
```

## Maintenance and Updates

### Regular Updates

1. **Weekly:**
   - Review blocked queries
   - Check guardrail effectiveness

2. **Monthly:**
   - Update knowledge base documents
   - Reindex RAG system
   - Add new dataset examples

3. **Quarterly:**
   - Retrain model with new data
   - Update configuration
   - Review compliance alignment

### Version Control

```
Models:
- models/finetuned_lora/version_1.0/
- models/finetuned_lora/version_1.1/

Knowledge Base:
- knowledge_base/v1.0/
- knowledge_base/v1.1/

Dataset:
- data/bfsi_dataset_v1.0.json
- data/bfsi_dataset_v1.1.json
```

## Future Enhancements

### Planned Features

1. **Multi-turn Conversations:**
   - Session management
   - Context tracking
   - Follow-up handling

2. **Advanced RAG:**
   - Hybrid search (keyword + semantic)
   - Re-ranking
   - Multi-document synthesis

3. **Better Generation:**
   - Larger models (3B, 7B)
   - Fine-tuning on customer interactions
   - Reinforcement learning from feedback

4. **Enhanced Safety:**
   - LLM-based guardrails
   - Real-time compliance checking
   - Automatic PII detection

### Technical Debt

1. Add comprehensive unit tests
2. Implement proper logging framework
3. Add performance benchmarks
4. Create deployment automation
5. Implement A/B testing framework

---

## Conclusion

This architecture provides a robust, compliant, and efficient solution for BFSI call center automation. The three-tier design ensures accuracy while the comprehensive guardrails maintain safety and compliance. The system is designed for easy maintenance, updates, and scaling.

Key success factors:
- Quality dataset (150+ examples)
- Comprehensive knowledge base
- Regular updates and monitoring
- Continuous compliance review
