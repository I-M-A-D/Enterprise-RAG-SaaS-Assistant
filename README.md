# Enterprise RAG Knowledge Assistant for SaaS Operations #



An AI-powered Retrieval Augmented Generation (RAG) internal knowledge assistant for enterprises designed to help DevOps and (SaaS) Software as a Service operations teams find answers quickly across Standard Operating Procedures (SOPs) and JSON API documentation.
Instead of manually searching through long runbooks during an outage or onboarding workflow, engineers can ask plain-English questions and get verified, source-backed answers with built-in prompt injection protection.



# How it works :

```text
[User Question] 
      │
      ▼
[Prompt Injection Guardrail] ──(Blocks malicious inputs)──> [400 Policy Alert]
      │ (Safe Query)
      ▼
[HuggingFace Embeddings (all-MiniLM-L6-v2)]
      │
      ▼
[FAISS Vector Search + Metadata Filter] ──(Retrieves top-k SOP/API chunks)
      │
      ▼
[LLM Context Synthesis (Gemini Flash)] ──> [Verified Answer + Source Citations]
      │
      ▼
[Telemetry Logger (MongoDB / Local JSON)] ──> Tracks latency, tokens & relevance
```


# How to Run Locally :

1. *Clone the repository:*
   ```bash
   git clone https://github.com
   cd enterprise-rag-saas-assistant

2. *Create a virtual environment & install dependencies:*
   ```bash
   python -m venv .venv
   
   # Windows:
   .venv\Scripts\activate
   
   # Mac/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt

3. *Set up your environment variables:*
   Create a ".env" file in the root folder and add your free Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   MONGO_URI=(Leave `MONGO_URI` blank to use the automatic local JSON telemetry logger.)

4. *Run the accuracy & latency benchmark:*
   ```bash
   python evaluate.py

5. *Start the FastAPI server:*
   ```bash
   uvicorn main:app --reload
   
Open "http://127.0.0.---" in your browser to test the interactive API.



<img width="1920" height="1080" alt="Screenshot (1372)" src="https://github.com/user-attachments/assets/9cc00756-a1e0-4bc4-a602-d991172f2c06" />
<img width="1920" height="1080" alt="Screenshot (1374)" src="https://github.com/user-attachments/assets/10829ad6-e07c-4c9d-a696-ffa6e0938275" />
<img width="1920" height="1080" alt="Screenshot (1375)" src="https://github.com/user-attachments/assets/122fbeee-6a7d-4c9f-b002-2b186f57e90a" />
<img width="1920" height="1080" alt="Screenshot (1376)" src="https://github.com/user-attachments/assets/4c7b9a97-ebf2-4632-8489-0fb1b4385801" />
<img width="1920" height="1080" alt="Screenshot (1377)" src="https://github.com/user-attachments/assets/fa7626eb-d229-4cf6-9476-b7cf883e2f92" />
<img width="1920" height="1080" alt="Screenshot (1380)" src="https://github.com/user-attachments/assets/3d211458-be0d-4ca5-902d-4206a257aefe" />

