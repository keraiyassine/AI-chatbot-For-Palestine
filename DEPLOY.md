# Deploy to Hugging Face Spaces

## Quick Deploy

```bash
# 1. Login to HF (install cli if needed)
pip install huggingface-hub
huggingface-cli login

# 2. Create space (or do this via web UI)
# Go to: https://huggingface.co/spaces → Create new Space

# 3. Initialize and push
cd c:\Users\Noufel\Documents\GitHub\AI-powered-chatbot-For-Palestine

# Rename README for HF
mv README_SPACE.md README.md

# Push to HF
huggingface-cli repo create ai-palestine-smart-library --type space --sdk gradio

# Or if using git directly:
git init
git add .
git commit -m "Initial commit"
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/ai-palestine-smart-library
git push -u origin main
```

## Web UI Deploy (Easier)

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"**
3. Name: `ai-palestine-smart-library`
4. SDK: **Gradio**
5. Click **"Create Space"**
6. In Files tab → **"Upload files"**
7. Drag & drop:
   - `app.py`
   - `requirements.txt`
   - All folders (`rag/`, `ui/`, `agents/`, `generator/`)
   - `docs/` folder (with all 15 PDFs)
   - `README_SPACE.md` → rename to `README.md`
8. Go to **Settings → Variables and secrets**
9. Add all env vars from `.env`
10. Click **"Factory reboot"**

## Environment Variables to Set

In Space Settings → Secrets:

```
AIGRID_API_KEY_PRIMARY=sk-45q-JbHkwO1DHalLLZcVjw
AIGRID_API_KEY_SECONDARY=sk-kqO2K8ds3Ef0bXh1nkANAg
MODEL_PRIMARY=Qwen3-30B-A3B-Thinking
MODEL_SECONDARY=gpt-oss-120b
AIGRID_BASE_URL=http://app.ai-grid.io:4000/v1
HF_TOKEN=hf_your_token_here
```

## Verify Deployment

After reboot, check:
1. ✅ App loads without errors
2. ✅ "Loaded X documents" in logs
3. ✅ Ask: "What is the capital of France?" → Should say "Not found"
4. ✅ Ask a real question from your PDFs → Should answer with citations

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No module named X" | Add to `requirements.txt` |
| "API key invalid" | Check secrets in Space settings |
| "No documents found" | Verify `docs/` folder uploaded |
| Out of memory | Use CPU Basic (free) is fine |

## URL Format

Once deployed:
`https://huggingface.co/spaces/YOUR_USERNAME/ai-palestine-smart-library`
