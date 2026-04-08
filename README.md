---
title: RealWorldTasks OpenEnv
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: docker
app_file: inference.py
pinned: false
tags:
  - openenv
---

# OpenEnv: Real-World Task Environment

This project implements a realistic OpenEnv-compliant framework designed to evaluate AI agents on real-world business and data tasks, rather than simple games.

## 🌟 Overview

The environment simulates three progressively difficult tasks:
1. **EASY: Email Triage** - Classifying incoming emails and assigning priority based on content.
2. **MEDIUM: Data Cleaning** - Formatting messy datasets (handling missing variables, standardizing date formats and phone numbers).
3. **HARD: Customer Support** - Reading a support ticket, a chat transcript, and company policies to make a conclusive decision (e.g. resolve, refund) and drafting a corresponding response.

These tasks require reasoning, structure formatting, and adherence to specific instructions.

## 🛠️ Requirements & Setup

This repository is ready to be run locally or deployed as a Hugging Face Space using Docker.

```bash
# Set up a virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install Dependencies
pip install -r requirements.txt
```

### Environment Variables
To run the baseline evaluation with OpenAI, you must set the `HF_TOKEN` (or `OPENAI_API_KEY`) environment variable. Note: The prompt specifically uses `HF_TOKEN` for the OpenAI API Key in typical Hugging Face deployments mimicking serverless endpoints.

```bash
export HF_TOKEN="your_openai_api_key_or_hf_token"
```

## 🖥️ Interactive UI (New)

An interactive, visual interface has been integrated using **Streamlit**. It provides manual evaluation, side-by-side agent testing, and real-time step visualization.

To run the interactive web application locally:

```bash
streamlit run ui/app.py
```
This will launch a local server (typically at `http://localhost:8501`) where you can:
- **Manual Mode:** Test the task environment interactively with guided input forms.
- **Agent Mode:** Trigger an automated run to solve tasks automatically.
- **Visualizations:** See line charts tracking step-by-step rewards and cumulative agent progress.

## 🚀 Running baseline (Terminal)

If you prefer to run the baseline evaluation script using your terminal without the UI:

```bash
python inference.py
```

This simulates the agent loop programmatically, printing execution logs directly to stdout.

## 🐳 Docker (Hugging Face Spaces)

The `Dockerfile` is optimized to natively host the Streamlit UI. Packaging and running the OpenEnv container:

```bash
docker build -t openenv-tasks .
docker run -p 7860:7860 -e HF_TOKEN="your_token_here" openenv-tasks
```
Visit `http://localhost:7860` in your web browser.

## 🧩 Spaces and Models

The framework complies strictly with the OpenEnv specification:
- `step(action)` -> returns `(Observation, Reward, Done, Info)`
- `reset(task_id)`
- `state()`

All inputs and outputs are validated strictly using **Pydantic** to trace agent behavior and penalize hallucinations or malformed JSON payloads.
