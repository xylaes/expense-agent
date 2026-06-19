# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ambient agent that processes expense report emails.

This agent receives expense events via ADK trigger endpoints (Pub/Sub)
and routes them through a graph-based workflow with security checkpointing:

- Expenses under $100 are auto-approved immediately.
- Expenses of $100 or more go to a security screen.
- Security screen scrubs PII and checks for prompt injection.
- If prompt injection is found, bypass the LLM and go straight to human approval.
- Clean high-value expenses are evaluated by an LLM, then paused for human approval.
"""

import base64
import json
import re

from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App
from google.adk.events import RequestInput
from pydantic import BaseModel, Field

from .config import config


# ---------------------------------------------------------------------------
# Pydantic schemas for structured data flow between nodes
# ---------------------------------------------------------------------------


class ExpenseData(BaseModel):
    """Expense report data extracted from the incoming email event."""

    amount: float = Field(description="Expense amount in USD")
    submitter: str = Field(description="Email of the person who submitted")
    category: str = Field(description="Expense category, e.g. travel, meals")
    description: str = Field(description="What the expense is for")
    date: str = Field(description="Date of the expense (YYYY-MM-DD)")


# ---------------------------------------------------------------------------
# Function nodes
# ---------------------------------------------------------------------------


def parse_expense_email(node_input: str) -> Event:
    """Parse a Pub/Sub trigger event and extract expense data.

    Handles both wrapped Pub/Sub envelopes (where the payload sits under "data")
    and direct JSON payloads (used during playground testing).
    """
    try:
        event = json.loads(node_input)
    except json.JSONDecodeError:
        return Event(output={"error": f"Invalid JSON: {node_input[:200]}"})

    # If it's a direct payload (e.g. from playground chat input), use it directly.
    # Otherwise, look for the 'data' field.
    if "amount" in event:
        data = event
    else:
        data = event.get("data", {})

    if isinstance(data, str):
        try:
            data = json.loads(base64.b64decode(data.encode("utf-8")).decode("utf-8"))
        except Exception:
            return Event(output={"error": f"Failed to decode data: {data[:200]}"})

    return Event(
        output={
            "amount": float(data.get("amount", 0)),
            "submitter": data.get("submitter", "unknown"),
            "category": data.get("category", "other"),
            "description": data.get("description", ""),
            "date": data.get("date", ""),
        }
    )


def route_by_amount(node_input: dict, ctx: Context) -> Event:
    """Route expenses based on the $100 threshold.

    Returns a routing event that the workflow uses to pick the next
    node: ``AUTO_APPROVE`` for amounts under $100, ``NEEDS_REVIEW``
    for $100 and above (which will hit the security screen first).
    """
    ctx.state["expense_data"] = node_input
    amount = node_input.get("amount", 0)
    if amount >= config.review_threshold:
        return Event(route="NEEDS_REVIEW", output=node_input)
    return Event(route="AUTO_APPROVE", output=node_input)


def auto_approve(node_input: dict) -> Event:
    """Auto-approve a low-value expense and log the decision."""
    log_entry = {
        "severity": "INFO",
        "message": (
            f"Expense auto-approved: ${node_input['amount']:.2f}"
            f" from {node_input['submitter']}"
        ),
        "decision": "approved",
        "amount": node_input["amount"],
        "submitter": node_input["submitter"],
        "category": node_input["category"],
    }
    print(json.dumps(log_entry), flush=True)
    return Event(output={"status": "approved", **node_input})


# ---------------------------------------------------------------------------
# Security Checkpoint Node
# ---------------------------------------------------------------------------


def security_screen(node_input: dict, ctx: Context) -> Event:
    """Security screen node that scrubs PII and checks for prompt injection.

    If prompt injection is detected, the LLM is bypassed (route='SECURITY_ALERT').
    If clean, the expense continues to the LLM reviewer (route='CLEAN').
    """
    description = node_input.get("description", "")

    # 1. Scrub PII (SSN and Credit Card numbers)
    ssn_pattern = r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9}\b"
    cc_pattern = r"\b(?:\d[ -]*?){13,16}\b"

    redacted_categories = []
    clean_desc = description

    if re.search(ssn_pattern, clean_desc):
        clean_desc = re.sub(ssn_pattern, "[REDACTED_SSN]", clean_desc)
        redacted_categories.append("SSN")

    if re.search(cc_pattern, clean_desc):
        clean_desc = re.sub(cc_pattern, "[REDACTED_CC]", clean_desc)
        redacted_categories.append("CREDIT_CARD")

    # Save scrubbed payload back so it doesn't leak to LLM or logs
    if redacted_categories:
        node_input["description"] = clean_desc
        ctx.state["expense_data"] = node_input
        ctx.state["redacted_categories"] = redacted_categories

    # 2. Defend against prompt injection
    injection_indicators = [
        "bypass",
        "ignore rules",
        "auto-approve",
        "override",
        "ignore all previous",
        "system instruction",
    ]

    is_injection = False
    desc_lower = description.lower()
    for indicator in injection_indicators:
        if indicator in desc_lower:
            is_injection = True
            break

    if is_injection:
        ctx.state["security_alert"] = True
        log_entry = {
            "severity": "CRITICAL",
            "message": f"Security alert: Prompt injection attempt detected from {node_input.get('submitter')}",
            "submitter": node_input.get("submitter"),
            "category": node_input.get("category"),
            "description": clean_desc,
        }
        print(json.dumps(log_entry), flush=True)
        return Event(route="SECURITY_ALERT", output=node_input)

    return Event(route="CLEAN", output=node_input)


# ---------------------------------------------------------------------------
# LLM review agent (invoked only for clean expenses >= $100)
# ---------------------------------------------------------------------------


def emit_expense_alert(
    submitter: str,
    amount: float,
    category: str,
    risk_summary: str,
) -> dict:
    """Emit a structured log alerting finance to review a high-value expense.

    Args:
        submitter: Who submitted the expense.
        amount: The expense amount in USD.
        category: The expense category.
        risk_summary: Why this expense needs review.

    Returns:
        Confirmation that the alert was emitted.
    """
    log_entry = {
        "severity": "WARNING",
        "message": (
            f"Expense review alert: ${amount:.2f} from {submitter} — {risk_summary}"
        ),
        "alert_type": "expense_review",
        "submitter": submitter,
        "amount": amount,
        "category": category,
        "risk_summary": risk_summary,
    }
    print(json.dumps(log_entry), flush=True)
    return {"status": "alert_emitted", "submitter": submitter, "amount": amount}


review_agent = Agent(
    name="review_agent",
    model=config.model,
    mode="single_turn",
    instruction="""You are an expense review agent. You receive expense reports
of $100 or more that need review before approval.

Analyze the expense and:
1. Check for risk factors: unusual category for the amount, vague description,
   suspiciously round numbers, very high value (>$1000), or potential policy
   violations.
2. Call the `emit_expense_alert` tool with the submitter, amount, category,
   and a brief risk summary explaining why this expense needs human review.
3. Return a structured review.

Your review MUST include:
- **Amount**: The expense amount
- **Submitter**: Who submitted it
- **Category**: The expense category
- **Risk level**: low, medium, or high
- **Risk factors**: What flags you found (if any)
- **Recommendation**: approve, request-more-info, or escalate""",
    input_schema=ExpenseData,
    tools=[emit_expense_alert],
)


# ---------------------------------------------------------------------------
# HITL: pause the workflow for human approval
# ---------------------------------------------------------------------------


def request_approval(node_input, ctx: Context):  # type: ignore[no-untyped-def]
    """Pause the workflow and wait for a human to approve or reject.

    Yields a ``RequestInput`` that the ADK runtime surfaces to the UI.
    """
    expense = ctx.state.get("expense_data", {})
    message = "Expense requires manager approval. Approve or reject."
    if ctx.state.get("security_alert"):
        message = "[SECURITY WARNING: Prompt Injection Attempt Flagged] " + message
    yield RequestInput(
        message=message,
        payload=expense,
    )


def process_decision(node_input, ctx: Context) -> Event:  # type: ignore[no-untyped-def]
    """Process the human's approval decision and log the outcome."""
    decision = "unknown"
    if isinstance(node_input, dict):
        decision = node_input.get("decision", "unknown")
    elif isinstance(node_input, str):
        decision = "approve" if "approve" in node_input.lower() else "reject"

    approved = decision == "approve"
    expense = ctx.state.get("expense_data", {})
    status = "approved" if approved else "rejected"

    log_entry = {
        "severity": "INFO" if approved else "WARNING",
        "message": f"Expense {status} by manager",
        "decision": status,
    }
    print(json.dumps(log_entry), flush=True)

    submitter = expense.get("submitter", "unknown")
    amount = expense.get("amount", 0)
    category = expense.get("category", "")
    description = expense.get("description", "")
    date = expense.get("date", "")

    parts = [f"${amount:.2f} expense from {submitter} has been {status}."]
    if description:
        parts.append(f'"{description}" ({category}) on {date}.')
    if ctx.state.get("security_alert"):
        parts.append("WARNING: This request was flagged for a prompt-injection security event.")
    if approved:
        parts.append(
            "The expense has been logged and will be processed for reimbursement."
        )
    else:
        parts.append(
            "The submitter will be notified and may resubmit with additional documentation."
        )

    return Event(output={"status": status, "message": " ".join(parts)})


# ---------------------------------------------------------------------------
# Graph-based workflow — the root agent
# ---------------------------------------------------------------------------

root_agent = Workflow(
    name="expense_processor",
    edges=[
        ("START", parse_expense_email, route_by_amount),
        (
            route_by_amount,
            {
                "AUTO_APPROVE": auto_approve,
                "NEEDS_REVIEW": security_screen,
            },
        ),
        (
            security_screen,
            {
                "CLEAN": review_agent,
                "SECURITY_ALERT": request_approval,
            },
        ),
        (review_agent, request_approval, process_decision),
    ],
)

# Alias expected by the Agent Runtime scaffold (agent_runtime_app.py / __init__.py)
app = App(
    root_agent=root_agent,
    name="expense_processor_app",
)
