# Dataset Creation Guide

## Overview

You need to create a dataset of 150+ BFSI conversation examples in Alpaca format. This dataset will be used to fine-tune the language model for domain-specific responses.

## Dataset Format

### Alpaca JSON Format

```json
[
  {
    "instruction": "The user's query or question",
    "input": "Optional additional context (can be empty string)",
    "output": "Your professional, compliant response"
  },
  {
    "instruction": "Next query...",
    "input": "",
    "output": "Next response..."
  }
]
```

### Field Descriptions

**instruction**: The user's question or request
- Keep natural and conversational
- Include variations of the same question
- Cover different phrasings

**input**: Additional context or parameters (optional)
- Usually empty for most queries
- Use when the response depends on specific context
- Example: "For a loan of 5 lakhs at 12% interest"

**output**: Your response
- Professional and clear
- Compliant with regulations
- Consistent tone across all responses
- Include disclaimers where appropriate

## Required Coverage (150+ Examples)

### Category 1: Loan Eligibility (20 examples)
- Minimum salary requirements
- Age criteria
- Employment status
- Credit score requirements
- Income verification
- Document requirements

**Example:**
```json
{
  "instruction": "What is the minimum salary required for a personal loan?",
  "input": "",
  "output": "The minimum income requirements for a personal loan are:\n\nFor Salaried Employees:\n- Minimum monthly income: ₹25,000\n\nFor Self-Employed Individuals:\n- Minimum annual income: ₹3,00,000\n\nAdditionally, salaried employees should have at least 2 years of work experience with a minimum of 1 year in their current organization."
}
```

### Category 2: EMI and Calculations (15 examples)
- EMI calculation queries
- Interest rate questions
- Tenure options
- Prepayment impact
- Total interest calculations

### Category 3: Interest Rates (15 examples)
- Current interest rates
- Rate variations by credit score
- Special discounts
- Rate comparison queries
- Fixed vs reducing rate

### Category 4: Documentation (10 examples)
- Required documents for loan
- Document submission process
- Verification timeline
- Missing document scenarios
- Document format requirements

### Category 5: Payment Queries (15 examples)
- EMI payment methods
- Payment due dates
- Late payment penalties
- Missed payment consequences
- Payment schedule changes

### Category 6: Loan Application Status (10 examples)
- Application tracking
- Approval timeline
- Status check methods
- Reasons for delay
- Next steps after approval

### Category 7: Prepayment/Foreclosure (10 examples)
- Prepayment rules
- Foreclosure process
- Charges and penalties
- Part-payment options
- Prepayment benefits

### Category 8: Default and Penalties (10 examples)
- Late payment charges
- Default consequences
- Recovery process
- Credit score impact
- Restructuring options

### Category 9: General Customer Service (20 examples)
- Contact information
- Branch locations
- Customer support hours
- Complaint resolution
- Feedback submission

### Category 10: Edge Cases and Variations (35 examples)
- Loan top-up queries
- Multiple loan questions
- Joint loan applications
- Guarantor requirements
- Special cases

## Best Practices

### 1. Consistency
- Use the same terminology across all responses
- Maintain consistent formatting
- Keep tone professional and helpful
- Use consistent currency format (₹)

### 2. Accuracy
- Align with knowledge base documents
- Cross-verify all financial numbers
- Include appropriate disclaimers
- Never guess or hallucinate information

### 3. Compliance
- Add regulatory disclaimers where needed
- Avoid guaranteeing loan approval
- Include "verify with official sources" notes
- Never share sensitive information

### 4. Variation
- Include different phrasings of same question
- Cover formal and informal language
- Include typos and common mistakes
- Add context-specific variations

## Example Template

```json
{
  "instruction": "[USER QUERY]",
  "input": "[OPTIONAL CONTEXT]",
  "output": "[YOUR RESPONSE]\n\n[ADDITIONAL INFO IF NEEDED]\n\nNote: [DISCLAIMER IF APPROPRIATE]"
}
```

## Sample Responses - Good vs Bad

### ❌ Bad Response
```json
{
  "instruction": "What's the interest rate?",
  "input": "",
  "output": "It's 12%"
}
```

**Problems:**
- Too brief
- No context
- No disclaimers
- Not helpful

### ✅ Good Response
```json
{
  "instruction": "What's the interest rate?",
  "input": "",
  "output": "Our personal loan interest rates vary based on your credit profile:\n\nStandard Rates (Annual):\n- Credit Score 750+: 10.50% - 12.00%\n- Credit Score 700-749: 12.50% - 14.00%\n- Credit Score 650-699: 14.50% - 16.00%\n\nSpecial Discounts Available:\n- Government employees: 0.25% discount\n- Existing customers: 0.50% discount\n- Women borrowers: 0.25% discount\n\nNote: Please verify current rates and terms with our official documentation or customer support."
}
```

**Why it's good:**
- Comprehensive information
- Structured and clear
- Includes variations
- Has appropriate disclaimer

## Quality Checklist

For each example, verify:

- [ ] Query is natural and realistic
- [ ] Response is accurate and helpful
- [ ] Tone is professional and friendly
- [ ] Format is consistent with others
- [ ] Disclaimer included if needed
- [ ] No sensitive information revealed
- [ ] Aligned with knowledge base
- [ ] Grammar and spelling correct

## Creating the Dataset

### Step 1: Plan Your Coverage
```
1. List all query types you need to handle
2. Allocate examples per category
3. Ensure minimum 150 total examples
```

### Step 2: Write Examples
```
1. Start with sample dataset as reference
2. Write in batches by category
3. Review and edit for consistency
4. Verify against knowledge base
```

### Step 3: Validate
```
1. Check JSON syntax
2. Verify all fields present
3. Test sample queries
4. Review for quality
```

### Step 4: Test
```
python3 -c "
import json
data = json.load(open('data/bfsi_dataset.json'))
print(f'Total examples: {len(data)}')
print(f'Average response length: {sum(len(d[\"output\"]) for d in data) / len(data):.0f} chars')
"
```

## Common Mistakes to Avoid

1. **Too brief responses** - Aim for 50-200 words
2. **Inconsistent formatting** - Use same structure
3. **Missing disclaimers** - Add where needed
4. **Hallucinated numbers** - Only use real rates/fees
5. **Repetitive examples** - Create meaningful variations
6. **Informal tone** - Keep professional
7. **Out-of-domain content** - Stay focused on BFSI

## Incremental Approach

Don't try to create all 150+ at once:

**Week 1:** Create 50 examples (core categories)
**Week 2:** Add 50 more (variations and edge cases)
**Week 3:** Add final 50+ (comprehensive coverage)
**Week 4:** Review, refine, and train model

## Validation Script

Use this to validate your dataset:

```python
import json

def validate_dataset(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    print(f"Total examples: {len(data)}")
    
    # Check structure
    required_fields = ['instruction', 'input', 'output']
    for i, item in enumerate(data):
        for field in required_fields:
            if field not in item:
                print(f"Error: Example {i} missing '{field}'")
    
    # Check lengths
    avg_instruction = sum(len(d['instruction']) for d in data) / len(data)
    avg_output = sum(len(d['output']) for d in data) / len(data)
    
    print(f"Average instruction length: {avg_instruction:.0f} chars")
    print(f"Average output length: {avg_output:.0f} chars")
    
    # Find empty outputs
    empty = [i for i, d in enumerate(data) if not d['output'].strip()]
    if empty:
        print(f"Warning: {len(empty)} empty outputs at indices: {empty}")
    
    print("Validation complete!")

# Run it
validate_dataset('data/bfsi_dataset.json')
```

## Resources

- Use `data/bfsi_dataset_sample.json` as reference
- Review `knowledge_base/*.txt` for accurate information
- Check `docs/ARCHITECTURE.md` for system understanding
- Test examples with demo before training

## Next Steps After Creation

1. Validate dataset with script above
2. Run training: `cd src && python train_model.py`
3. Test with demo: `python demo.py --mode quick`
4. Evaluate responses and iterate if needed

---

Remember: **Quality over quantity**. 150 well-crafted examples are better than 300 rushed ones. Take your time, ensure accuracy, and maintain consistency throughout.
