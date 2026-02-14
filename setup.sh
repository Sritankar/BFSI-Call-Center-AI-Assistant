#!/bin/bash

# BFSI AI Assistant - Setup Script
# This script automates the initial setup process

set -e  # Exit on error

echo "=============================================="
echo "BFSI AI Assistant - Automated Setup"
echo "=============================================="
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "ℹ $1"
}

# Check Python version
print_info "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
required_version="3.8"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    print_success "Python $python_version found"
else
    print_error "Python 3.8+ required. Found $python_version"
    exit 1
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    print_info "Creating virtual environment..."
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_warning "Virtual environment already exists"
fi

# Activate virtual environment
print_info "Activating virtual environment..."
source venv/bin/activate
print_success "Virtual environment activated"

# Upgrade pip
print_info "Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
print_success "pip upgraded"

# Install requirements
print_info "Installing dependencies (this may take a few minutes)..."
pip install -r requirements.txt > /dev/null 2>&1
print_success "Dependencies installed"

# Check if dataset exists
if [ ! -f "data/bfsi_dataset.json" ]; then
    print_warning "Full dataset not found at data/bfsi_dataset.json"
    print_info "Using sample dataset for now"
    
    if [ -f "data/bfsi_dataset_sample.json" ]; then
        cp data/bfsi_dataset_sample.json data/bfsi_dataset.json
        print_success "Sample dataset copied to data/bfsi_dataset.json"
        print_warning "WARNING: This is only a 10-example sample!"
        print_warning "You need to create a full dataset with 150+ examples for production use"
    else
        print_error "Sample dataset not found either!"
        exit 1
    fi
else
    dataset_size=$(python3 -c "import json; print(len(json.load(open('data/bfsi_dataset.json'))))")
    print_success "Dataset found with $dataset_size examples"
    
    if [ "$dataset_size" -lt 150 ]; then
        print_warning "Dataset has only $dataset_size examples. Recommended: 150+"
    fi
fi

# Check knowledge base
print_info "Checking knowledge base..."
kb_files=$(ls knowledge_base/*.txt 2>/dev/null | wc -l)

if [ "$kb_files" -eq 0 ]; then
    print_error "No knowledge base documents found!"
    print_info "Add .txt files to knowledge_base/ directory"
    exit 1
else
    print_success "Found $kb_files knowledge base documents"
fi

# Index knowledge base
print_info "Indexing knowledge base..."
cd src
python3 -c "
from rag_retriever import RAGRetriever
import yaml

with open('../config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

rag = RAGRetriever(
    knowledge_base_path=config['RAG']['KNOWLEDGE_BASE_PATH'],
    embedding_model=config['DATASET']['EMBEDDING_MODEL'],
    chunk_size=config['RAG']['CHUNK_SIZE'],
    top_k=config['RAG']['TOP_K'],
    threshold=config['RAG']['RETRIEVAL_THRESHOLD']
)
rag.index_knowledge_base()
print('Knowledge base indexed successfully')
" 2>&1
cd ..
print_success "Knowledge base indexed"

# Ask about model training
echo ""
print_info "Ready to train the model?"
print_warning "Training will download TinyLlama (~4GB) and take 1-2 hours on CPU"
read -p "Train model now? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    print_info "Starting model training..."
    cd src
    python3 train_model.py
    cd ..
    print_success "Model training complete"
else
    print_warning "Skipping model training"
    print_info "Run 'cd src && python train_model.py' to train later"
fi

# Create necessary directories
print_info "Creating necessary directories..."
mkdir -p logs
mkdir -p chroma_db
mkdir -p models/training_output
print_success "Directories created"

# Summary
echo ""
echo "=============================================="
echo "Setup Complete!"
echo "=============================================="
echo ""
print_success "System is ready to use"
echo ""
echo "Next steps:"
echo ""
echo "1. If you skipped training, run:"
echo "   cd src && python train_model.py"
echo ""
echo "2. Test the system:"
echo "   cd src && python demo.py --mode quick"
echo ""
echo "3. Start interactive chat:"
echo "   cd src && python orchestrator.py"
echo ""
echo "4. Start API server:"
echo "   cd src && python api_server.py"
echo ""
echo "5. Run full demo:"
echo "   cd src && python demo.py --mode full"
echo ""

if [ "$dataset_size" -lt 150 ]; then
    echo "IMPORTANT REMINDERS:"
    echo ""
    print_warning "Create full dataset with 150+ examples"
    echo "   Edit data/bfsi_dataset.json"
    echo ""
fi

echo "For detailed documentation, see:"
echo "  • README.md - Quick start guide"
echo "  • docs/ARCHITECTURE.md - Technical details"
echo "  • docs/DEPLOYMENT.md - Production deployment"
echo ""

print_success "Setup script completed successfully!"
