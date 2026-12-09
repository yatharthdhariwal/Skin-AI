import sys
import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("  SkinAI — Vision Dermatology Screening Assistant Server  ")
    print("  Access web UI at: http://localhost:8000                 ")
    print("=" * 60)
    uvicorn.run("static.app:app", host="127.0.0.1", port=8000, reload=True)
