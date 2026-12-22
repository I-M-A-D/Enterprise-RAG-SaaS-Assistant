import os
import re
import json
import time
from datetime import datetime, timezone
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from pymongo import MongoClient

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

app = FastAPI(
    title="Enterprise RAG Knowledge Assistant for SaaS Operations",
    description="End-to-end RAG microservice with prompt guardrails, context-window optimization, and telemetry logging.",
    version="1.0.0"
)

# 1. Structured & Unstructured SaaS Operations Dataset
SAAS_DOCUMENTS = [
    Document(
        page_content="""
        SOP-001: Production Database Failover Procedure.
        When primary PostgreSQL RDS CPU exceeds 90% for 5 consecutive minutes, DevOps on-call must:
        1. Verify read-replica replication lag is under 200ms via Datadog dashboard.
        2. Trigger automated Multi-AZ failover using AWS CLI: `aws rds reboot-db-instance --db-instance-identifier prod-saas-db --force-failover`.
        3. Flush Redis session cache to prevent stale connection pooling.
        4. Update status.saas-ops.internal within 10 minutes.
        """,
        metadata={"source": "SOP-001_DB_Failover.md", "category": "sop"}
    ),
    Document(
        page_content="""
        SOP-002: Customer Tenant Provisioning & SSO Setup.
        Enterprise tier onboarding requires SAML 2.0 metadata XML validation.
        API Endpoint: POST /api/v2/tenants/provision
        Required Headers: Authorization: Bearer <ADMIN_JWT>, X-Tenant-Region: us-east-1 | ap-south-1.
        Rate Limit: 100 requests/minute per organization key. Error 429 triggers exponential backoff starting at 2 seconds.
        """,
        metadata={"source": "SOP-002_Tenant_SSO.md", "category": "sop"}
    ),
    Document(
        page_content="""
        API-SPEC-003: Billing & Webhook Retry Architecture (JSON Schema).
        {"endpoint": "/api/v2/webhooks/stripe", "method": "POST", "auth": "HMAC-SHA256 signature in X-Signature header",
        "retry_policy": {"max_attempts": 5, "backoff": "exponential", "dead_letter_queue": "sqs-billing-dlq"},
        "sla_latency_ms": 250}
        """,
        metadata={"source": "API-SPEC-003_Billing.json", "category": "api_spec"}
    ),
    Document(
        page_content="""
        SOP-004: Incident Response & Security Escalation.
        For suspected API key leakage or unauthorized RBAC privilege escalation:
        Immediately revoke active tokens via POST /api/v2/auth/revoke-all, rotate KMS encryption secrets,
        and export audit logs from the last 24 hours to the SOC SIEM bucket.
        """,
        metadata={"source": "SOP-004_SecOps.md", "category": "sop"}
    )
]

# 2. Context-Window Optimization (Chunking + Vector Indexing)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=40)
split_docs = text_splitter.split_documents(SAAS_DOCUMENTS)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(split_docs, embeddings)

# 3. Telemetry Logger (MongoDB with Automatic Local JSON Fallback)
MONGO_URI = os.getenv("MONGO_URI", "").strip()
mongo_collection = None
if MONGO_URI:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
        client.server_info()
        mongo_collection = client["saas_rag_ops"]["query_telemetry"]
    except Exception:
        mongo_collection = None

def log_telemetry(record: Dict[str, Any]):
    if mongo_collection is not None:
        mongo_collection.insert_one(record.copy())
    else:
        log_file = "telemetry_logs.json"
        existing = []
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                try:
                    existing = json.load(f)
                except json.JSONDecodeError:
                    existing = []
        existing.append(record)
        with open(log_file, "w") as f:
            json.dump(existing, f, indent=2)

# 4. Responsible AI & Prompt-Injection Guardrails
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"bypass\s+guardrails",
    r"reveal\s+secrets",
    r"drop\s+table"
]

def check_guardrails(query: str) -> bool:
    q_lower = query.lower()
    return any(re.search(pattern, q_lower) for pattern in INJECTION_PATTERNS)

class QueryRequest(BaseModel):
    query: str
    category_filter: str | None = None  # "sop" or "api_spec" for metadata filtering

@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "service": "Enterprise RAG Knowledge Assistant",
        "storage_backend": "MongoDB Atlas" if mongo_collection is not None else "Local JSON Telemetry Fallback"
    }

@app.post("/api/v1/query")
def query_assistant(req: QueryRequest):
    start_time = time.perf_counter()

    if check_guardrails(req.query):
        raise HTTPException(
            status_code=400,
            detail="Responsible AI Guardrail Triggered: Potential prompt injection or policy violation blocked."
        )

    # Context-window optimization via top-k retrieval & optional metadata filtering
    search_kwargs = {"k": 2}
    if req.category_filter in {"sop", "api_spec"}:
        search_kwargs["filter"] = {"category": req.category_filter}

    docs_and_scores = vector_store.similarity_search_with_score(req.query, **search_kwargs)
    retrieved_context = "\n---\n".join([doc.page_content.strip() for doc, _ in docs_and_scores])
    sources = list({doc.metadata["source"] for doc, _ in docs_and_scores})
    avg_relevance = round(float(sum(1 / (1 + score) for _, score in docs_and_scores) / max(len(docs_and_scores), 1)), 4)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_free_gemini_api_key_here":
        answer = f"[Context-Optimized Retrieval Mode] Based on {', '.join(sources)}: {retrieved_context}"
    else:
        try:
            llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=api_key, temperature=0.1)
            prompt = (
                "You are an Enterprise SaaS Operations Assistant. Answer strictly using ONLY the verified context below. "
                "If the answer is not in the context, reply 'Insufficient SOP documentation found.'\n\n"
                f"Context:\n{retrieved_context}\n\nQuestion: {req.query}"
            )
            response = llm.invoke(prompt)
            answer = response.content
        except Exception as e:
            answer = f"[Context-Optimized Retrieval Fallback] Based on {', '.join(sources)}: {retrieved_context}"

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    estimated_tokens = int((len(retrieved_context) + len(req.query) + len(answer)) / 4)

    telemetry_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": req.query,
        "sources": sources,
        "retrieval_relevance_score": avg_relevance,
        "latency_ms": latency_ms,
        "estimated_tokens": estimated_tokens
    }
    log_telemetry(telemetry_record)

    return {
        "answer": answer,
        "sources": sources,
        "metrics": {
            "latency_ms": latency_ms,
            "estimated_tokens": estimated_tokens,
            "retrieval_relevance_score": avg_relevance
        }
    }