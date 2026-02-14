# BFSI AI Assistant - Deployment Guide

This guide covers deploying the BFSI AI Assistant in various environments.

## Table of Contents
1. [Local Development Setup](#local-development-setup)
2. [Production Deployment](#production-deployment)
3. [Docker Deployment](#docker-deployment)
4. [Cloud Deployment](#cloud-deployment)
5. [Monitoring and Maintenance](#monitoring-and-maintenance)

---

## Local Development Setup

### Prerequisites
- Python 3.8 or higher
- 8GB RAM minimum (16GB recommended)
- 10GB free disk space
- Git

### Step-by-Step Setup

#### 1. Environment Setup
```bash
# Create project directory
mkdir bfsi-assistant && cd bfsi-assistant

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate  # Linux/Mac
# OR
venv\Scripts\activate  # Windows

# Upgrade pip
pip install --upgrade pip
```

#### 2. Install Dependencies
```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
python -c "import torch; import transformers; print('Success!')"
```

#### 3. Configure the System
```bash
# Edit configuration
nano config/config.yaml

# Important settings to verify:
# - MODEL.DEVICE: "cpu" or "cuda"
# - DATASET.PATH: Correct path to dataset
# - RAG.KNOWLEDGE_BASE_PATH: Correct path to knowledge base
```

#### 4. Prepare Data

**Create Full Dataset:**
```bash
# You need to create data/bfsi_dataset.json with 150+ examples
# Sample provided in data/bfsi_dataset_sample.json

# Verify dataset format
python -c "import json; data=json.load(open('data/bfsi_dataset.json')); print(f'{len(data)} examples loaded')"
```

**Add Knowledge Base Documents:**
```bash
# Add documents to knowledge_base/
cp /path/to/your/docs/*.txt knowledge_base/

# Verify documents
ls -lh knowledge_base/
```

#### 5. Index Knowledge Base
```bash
cd src
python -c "from orchestrator import BFSIAssistant; assistant = BFSIAssistant(); assistant.rag.index_knowledge_base()"
cd ..
```

#### 6. Train the Model
```bash
cd src
python train_model.py
cd ..

# This will:
# - Download TinyLlama base model (~4GB)
# - Fine-tune with LoRA
# - Save to models/finetuned_lora/
```

#### 7. Test the System
```bash
# Interactive chat
cd src
python orchestrator.py

# Test API
python api_server.py
# In another terminal:
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the minimum salary for a loan?"}'
```

---

## Production Deployment

### Hardware Requirements

**Minimum (CPU-only):**
- 4 CPU cores
- 8GB RAM
- 20GB SSD storage
- 100 Mbps network

**Recommended (GPU):**
- 8 CPU cores
- 16GB RAM
- NVIDIA GPU with 8GB VRAM
- 50GB SSD storage
- 1 Gbps network

### Production Configuration

#### 1. Optimize for Production

**config/config.yaml:**
```yaml
MODEL:
  DEVICE: "cuda"  # Use GPU
  MAX_LENGTH: 512
  
DATASET:
  SIMILARITY_THRESHOLD: 0.87  # Slightly higher for production
  
API:
  HOST: "0.0.0.0"
  PORT: 8000
  LOG_LEVEL: "warning"  # Reduce log verbosity
```

#### 2. Set Up Process Manager

**Using systemd (Linux):**

Create `/etc/systemd/system/bfsi-assistant.service`:
```ini
[Unit]
Description=BFSI AI Assistant
After=network.target

[Service]
Type=simple
User=www-data
WorkingDirectory=/opt/bfsi-assistant
Environment="PATH=/opt/bfsi-assistant/venv/bin"
ExecStart=/opt/bfsi-assistant/venv/bin/python /opt/bfsi-assistant/src/api_server.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable bfsi-assistant
sudo systemctl start bfsi-assistant
sudo systemctl status bfsi-assistant
```

#### 3. Set Up Reverse Proxy

**Nginx Configuration:**

Create `/etc/nginx/sites-available/bfsi-assistant`:
```nginx
upstream bfsi_backend {
    server 127.0.0.1:8000;
}

server {
    listen 80;
    server_name your-domain.com;

    # Redirect HTTP to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name your-domain.com;

    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;

    # Security headers
    add_header X-Content-Type-Options nosniff;
    add_header X-Frame-Options DENY;
    add_header X-XSS-Protection "1; mode=block";

    location / {
        proxy_pass http://bfsi_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # Timeouts
        proxy_connect_timeout 60s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;
    }

    # Health check endpoint
    location /health {
        proxy_pass http://bfsi_backend/health;
        access_log off;
    }
}
```

Enable site:
```bash
sudo ln -s /etc/nginx/sites-available/bfsi-assistant /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

#### 4. SSL/TLS Setup

**Using Let's Encrypt:**
```bash
sudo apt-get install certbot python3-certbot-nginx
sudo certbot --nginx -d your-domain.com
```

---

## Docker Deployment

### Dockerfile

Create `Dockerfile`:
```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY config/ ./config/
COPY src/ ./src/
COPY data/ ./data/
COPY knowledge_base/ ./knowledge_base/
COPY models/ ./models/

# Create directories for persistence
RUN mkdir -p /app/logs /app/chroma_db

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["python", "src/api_server.py"]
```

### Docker Compose

Create `docker-compose.yml`:
```yaml
version: '3.8'

services:
  bfsi-assistant:
    build: .
    container_name: bfsi-assistant
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - ./knowledge_base:/app/knowledge_base
      - ./models:/app/models
      - ./logs:/app/logs
      - ./chroma_db:/app/chroma_db
    environment:
      - PYTHONUNBUFFERED=1
    restart: unless-stopped
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
        reservations:
          memory: 4G

  nginx:
    image: nginx:alpine
    container_name: bfsi-nginx
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - bfsi-assistant
    restart: unless-stopped
```

### Build and Run

```bash
# Build image
docker-compose build

# Start services
docker-compose up -d

# View logs
docker-compose logs -f bfsi-assistant

# Stop services
docker-compose down

# Update and restart
docker-compose pull
docker-compose up -d --force-recreate
```

---

## Cloud Deployment

### AWS EC2

#### 1. Launch EC2 Instance

**Specifications:**
- Instance type: t3.xlarge (4 vCPU, 16GB RAM)
- AMI: Ubuntu 22.04 LTS
- Storage: 50GB gp3
- Security group: Allow ports 22, 80, 443

#### 2. Initial Setup

```bash
# Connect to instance
ssh -i your-key.pem ubuntu@your-instance-ip

# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install dependencies
sudo apt-get install -y python3-pip python3-venv nginx certbot
```

#### 3. Deploy Application

```bash
# Clone repository
git clone <your-repo-url> /opt/bfsi-assistant
cd /opt/bfsi-assistant

# Set up environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure and train
# (Follow production deployment steps above)
```

#### 4. Configure Security Group

```
Inbound Rules:
- Port 22 (SSH): Your IP only
- Port 80 (HTTP): 0.0.0.0/0
- Port 443 (HTTPS): 0.0.0.0/0

Outbound Rules:
- All traffic: 0.0.0.0/0
```

### AWS ECS/Fargate

#### task-definition.json
```json
{
  "family": "bfsi-assistant",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "2048",
  "memory": "8192",
  "containerDefinitions": [
    {
      "name": "bfsi-assistant",
      "image": "your-ecr-repo/bfsi-assistant:latest",
      "portMappings": [
        {
          "containerPort": 8000,
          "protocol": "tcp"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/bfsi-assistant",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      },
      "healthCheck": {
        "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
        "interval": 30,
        "timeout": 5,
        "retries": 3
      }
    }
  ]
}
```

### Google Cloud Platform

#### Deploy to Cloud Run

```bash
# Build and push image
gcloud builds submit --tag gcr.io/YOUR_PROJECT/bfsi-assistant

# Deploy
gcloud run deploy bfsi-assistant \
  --image gcr.io/YOUR_PROJECT/bfsi-assistant \
  --platform managed \
  --region us-central1 \
  --memory 8Gi \
  --cpu 4 \
  --max-instances 10 \
  --allow-unauthenticated
```

---

## Monitoring and Maintenance

### Logging

**Configure loguru in production:**

```python
# src/logging_config.py
from loguru import logger
import sys

logger.remove()  # Remove default handler
logger.add(
    "/var/log/bfsi-assistant/app.log",
    rotation="100 MB",
    retention="30 days",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
)
logger.add(sys.stderr, level="ERROR")
```

### Monitoring Metrics

**Using Prometheus:**

```python
# Add to api_server.py
from prometheus_client import Counter, Histogram, start_http_server

query_counter = Counter('queries_total', 'Total queries')
latency_histogram = Histogram('query_latency_seconds', 'Query latency')

@latency_histogram.time()
def process_query_wrapper(query):
    query_counter.inc()
    return assistant.process_query(query)
```

### Health Checks

```bash
# Automated health check script
#!/bin/bash
response=$(curl -s http://localhost:8000/health)
if echo "$response" | grep -q "healthy"; then
    exit 0
else
    echo "Health check failed"
    systemctl restart bfsi-assistant
    exit 1
fi
```

Run via cron:
```cron
*/5 * * * * /opt/bfsi-assistant/health_check.sh
```

### Backup Strategy

```bash
#!/bin/bash
# backup.sh
DATE=$(date +%Y%m%d_%H%M%S)
BACKUP_DIR="/backups/bfsi-assistant"

# Backup models
tar -czf $BACKUP_DIR/models_$DATE.tar.gz models/

# Backup knowledge base
tar -czf $BACKUP_DIR/knowledge_$DATE.tar.gz knowledge_base/

# Backup dataset
cp data/bfsi_dataset.json $BACKUP_DIR/dataset_$DATE.json

# Cleanup old backups (keep 30 days)
find $BACKUP_DIR -mtime +30 -delete
```

Run daily:
```cron
0 2 * * * /opt/bfsi-assistant/backup.sh
```

### Update Procedure

```bash
# 1. Backup current state
./backup.sh

# 2. Pull latest code
cd /opt/bfsi-assistant
git pull origin main

# 3. Update dependencies
source venv/bin/activate
pip install -r requirements.txt --upgrade

# 4. Retrain if dataset updated
cd src
python train_model.py

# 5. Reindex knowledge base if documents updated
python -c "from orchestrator import BFSIAssistant; assistant = BFSIAssistant(); assistant.rag.index_knowledge_base()"

# 6. Restart service
sudo systemctl restart bfsi-assistant

# 7. Verify
curl http://localhost:8000/health
```

### Performance Tuning

**For High Load:**

1. **Enable caching:**
```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_dataset_match(query):
    return dataset_matcher.get_response(query)
```

2. **Use gunicorn for multiple workers:**
```bash
gunicorn src.api_server:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

3. **Add Redis for response caching:**
```python
import redis
r = redis.Redis(host='localhost', port=6379)

def get_cached_response(query):
    cached = r.get(f"response:{query}")
    if cached:
        return json.loads(cached)
    # Generate response
    r.setex(f"response:{query}", 3600, json.dumps(response))
```

---

## Troubleshooting

### Common Issues

**Issue: Out of memory**
```bash
# Check memory usage
free -h

# Solutions:
# 1. Reduce batch size in config
# 2. Use CPU instead of GPU for small instances
# 3. Increase swap space
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

**Issue: Slow responses**
```bash
# Profile the application
python -m cProfile -o profile.stats src/api_server.py

# Analyze
python -m pstats profile.stats
```

**Issue: Model download fails**
```bash
# Use offline mode with pre-downloaded models
HF_DATASETS_OFFLINE=1 python src/orchestrator.py
```

---

## Security Checklist

- [ ] HTTPS enabled with valid certificate
- [ ] Firewall configured (UFW/iptables)
- [ ] SSH key-based authentication only
- [ ] Regular security updates applied
- [ ] API rate limiting enabled
- [ ] Secrets stored in environment variables
- [ ] Logs rotated and monitored
- [ ] Backups tested and verified
- [ ] Health checks configured
- [ ] Monitoring alerts set up

---

This deployment guide should be adapted based on your specific infrastructure and requirements. Always test thoroughly in a staging environment before deploying to production.
