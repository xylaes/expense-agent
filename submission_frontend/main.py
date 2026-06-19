import os
import json
import logging
import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import vertexai
from vertexai.preview import reasoning_engines
from google.adk.sessions.vertex_ai_session_service import VertexAiSessionService

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("expense_manager_dashboard")

app = FastAPI(title="Expense Manager Dashboard")

# Read environment variables
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0720914706")
AGENT_RUNTIME_ID = os.environ.get("AGENT_RUNTIME_ID")

if not AGENT_RUNTIME_ID:
    raise ValueError("AGENT_RUNTIME_ID environment variable is required")

logger.info(f"Initializing dashboard with Project: {PROJECT_ID}, Agent Runtime ID: {AGENT_RUNTIME_ID}")

# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location="us-west1")

# Extract reasoning engine ID (numeric suffix if given as resource name)
reasoning_engine_id = AGENT_RUNTIME_ID.split("/")[-1]

# Initialize ADK Vertex AI Session Service
session_service = VertexAiSessionService(
    project=PROJECT_ID,
    location="us-west1",
    agent_engine_id=reasoning_engine_id
)

# Initialize Reasoning Engine client for querying/resuming
remote_app = reasoning_engines.ReasoningEngine(AGENT_RUNTIME_ID)

# Pydantic model for actions
class ActionPayload(BaseModel):
    approved: bool
    interrupt_id: str

@app.get("/api/pending")
async def get_pending_approvals():
    try:
        # 1. List all sessions for the agent
        logger.info(f"Listing sessions for reasoning engine: {reasoning_engine_id}")
        sessions_response = await session_service.list_sessions(app_name=reasoning_engine_id)
        
        pending_items = []
        
        # 2. For each session, fetch events and find unresolved interrupts
        for sess in sessions_response.sessions:
            logger.info(f"Fetching session history for session: {sess.id} (user: {sess.user_id})")
            full_session = await session_service.get_session(
                app_name=reasoning_engine_id,
                user_id=sess.user_id,
                session_id=sess.id
            )
            
            if not full_session or not full_session.events:
                continue
                
            calls = {}
            responses = set()
            
            for event in full_session.events:
                parts = []
                if event.content:
                    parts = getattr(event.content, 'parts', None) or []
                
                for part in parts:
                    fc = getattr(part, 'function_call', None)
                    fr = getattr(part, 'function_response', None)
                    
                    if not fc and isinstance(part, dict):
                        fc = part.get('function_call')
                    if not fr and isinstance(part, dict):
                        fr = part.get('function_response')
                        
                    if fc:
                        fc_name = getattr(fc, 'name', None) or (fc.get('name') if isinstance(fc, dict) else None)
                        fc_id = getattr(fc, 'id', None) or (fc.get('id') if isinstance(fc, dict) else None)
                        fc_args = getattr(fc, 'args', None) or (fc.get('args') if isinstance(fc, dict) else None)
                        
                        if fc_name == "adk_request_input":
                            calls[fc_id] = {
                                "session_id": sess.id,
                                "user_id": sess.user_id,
                                "interrupt_id": fc_id,
                                "args": fc_args,
                                "timestamp": event.timestamp,
                            }
                    if fr:
                        fr_name = getattr(fr, 'name', None) or (fr.get('name') if isinstance(fr, dict) else None)
                        fr_id = getattr(fr, 'id', None) or (fr.get('id') if isinstance(fr, dict) else None)
                        
                        if fr_name == "adk_request_input":
                            responses.add(fr_id)
            
            # Find unresolved calls
            for cid, cinfo in calls.items():
                if cid not in responses:
                    args = cinfo["args"] or {}
                    payload = args.get("payload") or args
                    if isinstance(payload, str):
                        try:
                            payload = json.loads(payload)
                        except Exception:
                            payload = {}
                            
                    pending_items.append({
                        "session_id": cinfo["session_id"],
                        "user_id": cinfo["user_id"],
                        "interrupt_id": cinfo["interrupt_id"],
                        "amount": payload.get("amount", 0.0),
                        "submitter": payload.get("submitter", "Unknown"),
                        "category": payload.get("category", "Other"),
                        "description": payload.get("description", "No description provided"),
                        "date": payload.get("date", ""),
                        "message": args.get("message", "Expense requires manager approval."),
                        "timestamp": cinfo["timestamp"]
                    })
                    
        return pending_items
    except Exception as e:
        logger.error(f"Error fetching pending approvals: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/action/{session_id}")
async def action_session(session_id: str, payload: ActionPayload):
    try:
        # Resume payload structured as expected by ADK runner
        resume_payload = {
            "role": "user",
            "parts": [
                {
                    "function_response": {
                        "id": payload.interrupt_id,
                        "name": "adk_request_input",
                        "response": {
                            "approved": payload.approved
                        }
                    }
                }
            ]
        }
        
        logger.info(f"Resuming session {session_id} on engine {reasoning_engine_id} with approved={payload.approved}")
        
        # Invoke the reasoning engine using the stream endpoint
        response_stream = remote_app.execution_api_client.stream_query_reasoning_engine(
            request={
                "name": remote_app.resource_name,
                "input": {
                    "message": resume_payload,
                    "user_id": "default-user",
                    "session_id": session_id,
                },
                "class_method": "async_stream_query",
            }
        )
        
        # Consume the stream to collect any text responses
        final_text = ""
        for chunk in response_stream:
            try:
                data_bytes = getattr(chunk, 'data', b"")
                if not data_bytes and hasattr(chunk, 'response'):
                    data_bytes = getattr(chunk.response, 'data', b"")
                
                if data_bytes:
                    data_str = data_bytes.decode('utf-8')
                    for line in data_str.strip().split('\n'):
                        if line:
                            event_data = json.loads(line)
                            content = event_data.get('content')
                            if content and 'parts' in content:
                                for part in content['parts']:
                                    if 'text' in part:
                                        final_text += part['text']
            except Exception as pe:
                logger.warning(f"Error parsing stream chunk: {pe}")
                
        # Fallback: read the session history directly if the stream didn't capture the final text
        if not final_text:
            logger.info("Stream was empty, fetching latest session history as fallback...")
            full_sess = await session_service.get_session(
                app_name=reasoning_engine_id,
                user_id="default-user",
                session_id=session_id
            )
            if full_sess and full_sess.events:
                for event in reversed(full_sess.events):
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if getattr(part, 'text', None):
                                final_text += part.text
                        if final_text:
                            break
                            
        return {"status": "success", "final_review": final_text or "Session successfully resumed."}
    except Exception as e:
        logger.error(f"Error resuming session: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Expense Manager Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-color: #0b0f19;
                --card-bg: rgba(255, 255, 255, 0.05);
                --card-border: rgba(255, 255, 255, 0.08);
                --accent-color: #4f46e5;
                --accent-glow: rgba(79, 70, 229, 0.2);
                --text-primary: #f3f4f6;
                --text-secondary: #9ca3af;
                --success-color: #10b981;
                --success-glow: rgba(16, 185, 129, 0.15);
                --error-color: #ef4444;
                --error-glow: rgba(239, 68, 68, 0.15);
            }

            body {
                margin: 0;
                padding: 0;
                font-family: 'Outfit', 'Inter', sans-serif;
                background-color: var(--bg-color);
                color: var(--text-primary);
                background-image: 
                    radial-gradient(circle at 10% 20%, rgba(79, 70, 229, 0.18) 0%, transparent 50%),
                    radial-gradient(circle at 90% 80%, rgba(16, 185, 129, 0.12) 0%, transparent 50%);
                background-attachment: fixed;
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                overflow-x: hidden;
            }

            header {
                padding: 30px 50px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid var(--card-border);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                position: sticky;
                top: 0;
                z-index: 100;
            }

            header h1 {
                margin: 0;
                font-weight: 800;
                font-size: 28px;
                letter-spacing: -0.5px;
                background: linear-gradient(135deg, #fff 0%, #a5b4fc 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .badge {
                background: rgba(79, 70, 229, 0.2);
                border: 1px solid rgba(79, 70, 229, 0.4);
                padding: 6px 14px;
                border-radius: 20px;
                font-size: 13px;
                font-weight: 600;
                color: #a5b4fc;
                letter-spacing: 0.5px;
            }

            .container {
                max-width: 1200px;
                margin: 40px auto;
                padding: 0 20px;
                flex: 1;
                width: 100%;
                box-sizing: border-box;
            }

            .grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
                gap: 30px;
            }

            .card {
                background: var(--card-bg);
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border: 1px solid var(--card-border);
                border-radius: 20px;
                padding: 26px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                position: relative;
                overflow: hidden;
            }

            .card::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: radial-gradient(circle at top right, rgba(255,255,255,0.03), transparent 60%);
                pointer-events: none;
            }

            .card:hover {
                transform: translateY(-6px);
                border-color: rgba(255, 255, 255, 0.15);
                box-shadow: 0 12px 40px 0 var(--accent-glow);
            }

            .card-header {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                margin-bottom: 20px;
            }

            .card-amount {
                font-size: 32px;
                font-weight: 800;
                color: #fff;
                margin: 0;
                letter-spacing: -1px;
            }

            .card-category {
                font-size: 11px;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 1px;
                background: rgba(255, 255, 255, 0.08);
                padding: 4px 10px;
                border-radius: 12px;
                color: var(--text-secondary);
            }

            .card-body {
                margin-bottom: 24px;
            }

            .card-title {
                font-size: 18px;
                font-weight: 600;
                margin: 0 0 8px 0;
                color: #fff;
            }

            .card-meta {
                font-size: 14px;
                color: var(--text-secondary);
                margin-bottom: 12px;
                display: flex;
                flex-direction: column;
                gap: 4px;
            }

            .card-meta span strong {
                color: var(--text-primary);
            }

            .card-warning {
                background: rgba(239, 68, 68, 0.1);
                border: 1px solid rgba(239, 68, 68, 0.2);
                border-radius: 10px;
                padding: 10px 14px;
                font-size: 13px;
                color: #fca5a5;
                margin-top: 14px;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .actions {
                display: flex;
                gap: 12px;
            }

            button {
                flex: 1;
                padding: 12px 20px;
                border-radius: 12px;
                font-size: 14px;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s ease;
                border: none;
                outline: none;
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
            }

            .btn-approve {
                background: var(--success-color);
                color: #fff;
            }

            .btn-approve:hover {
                background: #059669;
                box-shadow: 0 0 20px var(--success-glow);
            }

            .btn-reject {
                background: var(--error-color);
                color: #fff;
            }

            .btn-reject:hover {
                background: #dc2626;
                box-shadow: 0 0 20px var(--error-glow);
            }

            /* Sliding Review Panel */
            .panel {
                position: fixed;
                top: 0;
                right: -460px;
                width: 440px;
                height: 100vh;
                background: rgba(10, 15, 30, 0.95);
                backdrop-filter: blur(20px);
                -webkit-backdrop-filter: blur(20px);
                border-left: 1px solid var(--card-border);
                transition: right 0.4s cubic-bezier(0.4, 0, 0.2, 1);
                padding: 40px;
                box-sizing: border-box;
                z-index: 1000;
                box-shadow: -15px 0 35px rgba(0, 0, 0, 0.6);
                display: flex;
                flex-direction: column;
            }

            .panel.open {
                right: 0;
            }

            .panel-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 30px;
            }

            .panel-header h2 {
                margin: 0;
                font-weight: 800;
                font-size: 24px;
                background: linear-gradient(135deg, #fff 0%, #a5b4fc 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .close-btn {
                background: rgba(255,255,255,0.05);
                border: 1px solid var(--card-border);
                width: 36px;
                height: 36px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                cursor: pointer;
                color: #fff;
                font-weight: 600;
                transition: background 0.2s;
            }

            .close-btn:hover {
                background: rgba(255,255,255,0.15);
            }

            .panel-body {
                flex: 1;
                overflow-y: auto;
                padding-right: 10px;
            }

            .review-box {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid var(--card-border);
                border-radius: 14px;
                padding: 20px;
                font-size: 15px;
                line-height: 1.6;
                white-space: pre-wrap;
                color: #e5e7eb;
            }

            .overlay {
                position: fixed;
                top: 0;
                left: 0;
                width: 100vw;
                height: 100vh;
                background: rgba(0, 0, 0, 0.5);
                backdrop-filter: blur(4px);
                opacity: 0;
                pointer-events: none;
                transition: opacity 0.3s ease;
                z-index: 999;
            }

            .overlay.active {
                opacity: 1;
                pointer-events: auto;
            }

            /* Loading spinner */
            .spinner {
                width: 18px;
                height: 18px;
                border: 2px solid rgba(255,255,255,0.3);
                border-top: 2px solid #fff;
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
                display: none;
            }

            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }

            .no-pending {
                grid-column: 1 / -1;
                text-align: center;
                padding: 60px 40px;
                background: var(--card-bg);
                border: 1px dashed var(--card-border);
                border-radius: 20px;
                color: var(--text-secondary);
                font-size: 16px;
            }
        </style>
    </head>
    <body>
        <header>
            <h1>Expense Approvals</h1>
            <div class="badge" id="pending-count">0 PENDING</div>
        </header>

        <div class="container">
            <div class="grid" id="dashboard-grid">
                <!-- Loaded dynamically -->
            </div>
        </div>

        <!-- Overlay -->
        <div class="overlay" id="panel-overlay"></div>

        <!-- Sliding Panel -->
        <div class="panel" id="review-panel">
            <div class="panel-header">
                <h2>Compliance Review</h2>
                <div class="close-btn" id="panel-close">&times;</div>
            </div>
            <div class="panel-body">
                <div class="review-box" id="review-content">Loading final review...</div>
            </div>
        </div>

        <script>
            async function fetchPending() {
                const grid = document.getElementById('dashboard-grid');
                grid.innerHTML = '<div class="no-pending">Fetching approvals...</div>';
                
                try {
                    const response = await fetch('/api/pending');
                    const data = await response.json();
                    
                    document.getElementById('pending-count').innerText = `${data.length} PENDING`;
                    
                    if (data.length === 0) {
                        grid.innerHTML = '<div class="no-pending">✨ All clear! No pending manager approvals found.</div>';
                        return;
                    }
                    
                    grid.innerHTML = '';
                    data.forEach(item => {
                        const dateStr = item.date ? new Date(item.date).toLocaleDateString(undefined, {dateStyle: 'medium'}) : 'Unknown Date';
                        const isSecurityAlert = item.message.includes('SECURITY WARNING') || item.message.includes('Prompt Injection');
                        
                        const card = document.createElement('div');
                        card.className = 'card';
                        card.innerHTML = `
                            <div class="card-header">
                                <span class="card-category">${item.category}</span>
                                <h3 class="card-amount">$${item.amount.toFixed(2)}</h3>
                            </div>
                            <div class="card-body">
                                <h4 class="card-title">${item.description || 'No Description'}</h4>
                                <div class="card-meta">
                                    <span>From: <strong>${item.submitter}</strong></span>
                                    <span>Date: <strong>${dateStr}</strong></span>
                                    <span>Session: <code style="font-size:11px;">${item.session_id.substring(0, 8)}...</code></span>
                                </div>
                                ${isSecurityAlert ? `
                                    <div class="card-warning">
                                        <svg width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
                                            <path d="M7.938 2.016A.13.13 0 0 1 8.002 2a.13.13 0 0 1 .063.016.146.146 0 0 1 .054.057l6.857 11.667c.036.06.035.124.002.183a.163.163 0 0 1-.054.06.116.116 0 0 1-.066.017H1.146a.115.115 0 0 1-.066-.017.163.163 0 0 1-.054-.06.176.176 0 0 1 .002-.183L7.884 2.073a.147.147 0 0 1 .054-.057zm1.044-.45a1.13 1.13 0 0 0-1.96 0L.165 13.233c-.457.778.091 1.767.98 1.767h13.713c.889 0 1.438-.99.98-1.767L8.982 1.566z"/>
                                            <path d="M7.002 12a1 1 0 1 1 2 0 1 1 0 0 1-2 0zM7.1 5.995a.905.905 0 1 1 1.8 0l-.35 3.507a.552.552 0 0 1-1.1 0L7.1 5.995z"/>
                                        </svg>
                                        Prompt Injection Detected
                                    </div>
                                ` : ''}
                            </div>
                            <div class="actions">
                                <button class="btn-approve" onclick="handleAction('${item.session_id}', '${item.interrupt_id}', true, this)">
                                    <span class="spinner"></span> Approve
                                </button>
                                <button class="btn-reject" onclick="handleAction('${item.session_id}', '${item.interrupt_id}', false, this)">
                                    <span class="spinner"></span> Reject
                                </button>
                            </div>
                        `;
                        grid.appendChild(card);
                    });
                } catch (e) {
                    grid.innerHTML = `<div class="no-pending" style="color:var(--error-color)">Failed to fetch approvals: ${e.message}</div>`;
                }
            }

            async function handleAction(sessionId, interruptId, approved, button) {
                const spinner = button.querySelector('.spinner');
                spinner.style.display = 'block';
                button.disabled = true;
                
                // Disable sister action button
                const card = button.closest('.card');
                const buttons = card.querySelectorAll('button');
                buttons.forEach(btn => btn.disabled = true);
                
                try {
                    const response = await fetch(`/api/action/${sessionId}`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ approved, interrupt_id: interruptId })
                    });
                    const result = await response.json();
                    
                    if (response.ok) {
                        openPanel(result.final_review);
                        fetchPending(); // Refresh list
                    } else {
                        alert(`Action failed: ${result.detail || 'Unknown error'}`);
                        buttons.forEach(btn => btn.disabled = false);
                        spinner.style.display = 'none';
                    }
                } catch (e) {
                    alert(`Network error: ${e.message}`);
                    buttons.forEach(btn => btn.disabled = false);
                    spinner.style.display = 'none';
                }
            }

            function openPanel(content) {
                document.getElementById('review-content').innerText = content;
                document.getElementById('review-panel').classList.add('open');
                document.getElementById('panel-overlay').classList.add('active');
            }

            function closePanel() {
                document.getElementById('review-panel').classList.remove('open');
                document.getElementById('panel-overlay').classList.remove('active');
            }

            document.getElementById('panel-close').addEventListener('click', closePanel);
            document.getElementById('panel-overlay').addEventListener('click', closePanel);

            // Initial load
            fetchPending();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)
